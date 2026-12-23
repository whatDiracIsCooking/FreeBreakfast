//! `fb_relativistic::soc_partials` (#5642): each partial of the coupling
//! `s_IJ = Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²`, contracted with a seeded
//! direction, against a central difference of `s_IJ` along it.
//!
//! - **Orbital** (`C exp(tκ)`, κ seeded antisymmetric over all MOs):
//!   `D(t) = (s(t) − s(−t)) / 2t` at t = 1e-4, one Richardson level
//!   `(4 D(t/2) − D(t)) / 3`, truncation O(t⁴); bar 1e-8 relative to the
//!   directional derivative.
//! - **CI** (`c + t δc`) and **operator** (`h + t δh`, δh antisymmetric):
//!   `s_IJ` is quadratic in each, so `D(t)` at t = 1e-4 is exact but for
//!   rounding; bar 1e-11 relative.
//!
//! Two input sets, each with a flip pair and a difference pair:
//!
//! - **Seeded random** (`random`): orthonormal `C` (10 AOs, 2 inactive,
//!   (4, 4) active, 4 virtual), normalized vectors of a triplet-like
//!   (3, 1) and a singlet-like (2, 2) sector, antisymmetric `h^k`; no
//!   stationarity.
//! - **Formaldehyde** (`reference/data/spin_states/`): the committed
//!   CASCI(4,3) S₀, T₁ and T₂, the active orbitals completed to an
//!   S-orthonormal `C` (6 inactive, 29 virtual) from the AO overlap, and
//!   the committed Breit–Pauli triple `pnucxp_h{k}_ao`.

use std::time::Instant;

use fb_integrals_host::s_overlap::overlap;
use fb_relativistic::linalg::{eigh, unpack_lower};
use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::soc_partials::Coupling;
use fb_relativistic::spin_rdm::CiVector;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

const STEP: f64 = 1e-4;
const ORBITAL_BAR: f64 = 1e-8;
const EXACT_BAR: f64 = 1e-11;

/// Everything `s_IJ` is a function of.
#[derive(Clone)]
struct Inputs {
    orbitals: Vec<f64>,
    nao: usize,
    ncore: usize,
    h: [Vec<f64>; 3],
    bra: CiVector,
    ket: CiVector,
}

impl Inputs {
    fn coupling(&self) -> Coupling {
        Coupling::new(
            &self.orbitals,
            self.nao,
            self.ncore,
            &self.h,
            &self.bra,
            &self.ket,
        )
    }

    fn nmo(&self) -> usize {
        self.orbitals.len() / self.nao
    }
}

fn random(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn normalized(mut v: Vec<f64>) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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

/// The Gram–Schmidt orthonormal columns of `a` (`n × n`), twice.
fn orthonormal(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..2 {
        for j in 0..n {
            for i in 0..j {
                let overlap = dot(&a[n * i..n * (i + 1)], &a[n * j..n * (j + 1)]);
                for r in 0..n {
                    a[r + n * j] -= overlap * a[r + n * i];
                }
            }
            let norm = dot(&a[n * j..n * (j + 1)], &a[n * j..n * (j + 1)]).sqrt();
            a[n * j..n * (j + 1)].iter_mut().for_each(|x| *x /= norm);
        }
    }
    a
}

/// The relative error of `analytic` against `numeric`, printed, held to `bar`.
fn check(label: &str, analytic: f64, numeric: f64, bar: f64) {
    let error = (analytic - numeric).abs() / analytic.abs();
    println!("{label}: directional {analytic:.6e}, error {error:.2e} (bar {bar:.0e})");
    assert!(
        error <= bar,
        "{label}: {analytic:e} vs {numeric:e}, {error:e}"
    );
}

/// The three checks at `inputs`, directions from `rng`.
fn check_partials(label: &str, inputs: &Inputs, rng: &mut ChaCha8Rng) {
    let pair = inputs.coupling();
    println!("{label}: s_IJ = {:.6e}", pair.value());

    // Orbital: C exp(tκ).
    let started = Instant::now();
    let nmo = inputs.nmo();
    let kappa = antisymmetric(rng, nmo);
    let g = pair.orbital_gradient();
    let analytic = 0.5 * dot(&g, &kappa);
    let at = |t: f64| {
        let scaled: Vec<f64> = kappa.iter().map(|x| t * x).collect();
        let mut moved = inputs.clone();
        moved.orbitals = product(&inputs.orbitals, &expm(&scaled, nmo), inputs.nao, nmo);
        moved.coupling().value()
    };
    let central = |t: f64| (at(t) - at(-t)) / (2.0 * t);
    let numeric = (4.0 * central(STEP / 2.0) - central(STEP)) / 3.0;
    check(&format!("{label} orbital"), analytic, numeric, ORBITAL_BAR);
    // The inactive-virtual block is returned, as zeros.
    let (a0, a1) = (inputs.ncore, inputs.ncore + inputs.bra.norb());
    for q in (0..nmo).filter(|q| !(a0..a1).contains(q)) {
        for p in (0..nmo).filter(|p| !(a0..a1).contains(p)) {
            assert!(
                g[p + nmo * q] == 0.0,
                "{label}: g[{p}, {q}] outside the active rows"
            );
        }
    }
    println!("{label} orbital: {:.3} s", started.elapsed().as_secs_f64());

    // CI: c + t δc, each vector.
    let started = Instant::now();
    let grads = pair.ci_gradient();
    for (which, grad) in grads.iter().enumerate() {
        let vector = if which == 0 { &inputs.bra } else { &inputs.ket };
        let delta = random(rng, vector.coefficients().len());
        let analytic = dot(grad, &delta);
        let at = |t: f64| {
            let moved: Vec<f64> = vector
                .coefficients()
                .iter()
                .zip(&delta)
                .map(|(c, d)| c + t * d)
                .collect();
            let moved = CiVector::new(vector.norb(), vector.nelec(), moved).unwrap();
            let mut inputs = inputs.clone();
            if which == 0 {
                inputs.bra = moved;
            } else {
                inputs.ket = moved;
            }
            inputs.coupling().value()
        };
        let numeric = (at(STEP) - at(-STEP)) / (2.0 * STEP);
        let name = ["c_I", "c_J"][which];
        check(&format!("{label} {name}"), analytic, numeric, EXACT_BAR);
    }
    println!("{label} CI: {:.3} s", started.elapsed().as_secs_f64());

    // Operator: h + t δh.
    let started = Instant::now();
    let nao = inputs.nao;
    let p = pair.operator_gradient();
    let delta = [(); 3].map(|()| antisymmetric(rng, nao));
    let analytic: f64 = p.iter().zip(&delta).map(|(a, b)| dot(a, b)).sum();
    let at = |t: f64| {
        let mut moved = inputs.clone();
        for (h, d) in moved.h.iter_mut().zip(&delta) {
            h.iter_mut().zip(d).for_each(|(x, y)| *x += t * y);
        }
        moved.coupling().value()
    };
    let numeric = (at(STEP) - at(-STEP)) / (2.0 * STEP);
    check(&format!("{label} h^k"), analytic, numeric, EXACT_BAR);
    println!("{label} operator: {:.3} s", started.elapsed().as_secs_f64());
}

#[test]
fn partials_match_differences_at_random_inputs() {
    let started = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(5642);
    let (nao, ncore, ncas) = (10, 2, 4);
    let orbitals = orthonormal(random(&mut rng, nao * nao), nao);
    let h = [(); 3].map(|()| antisymmetric(&mut rng, nao));
    let vector = |rng: &mut ChaCha8Rng, sector: [usize; 2]| {
        let len = [0, 1]
            .map(|k| fb_relativistic::spin_rdm::strings(ncas, sector[k]).len())
            .iter()
            .product();
        CiVector::new(ncas, sector, normalized(random(rng, len))).unwrap()
    };
    let triplet = vector(&mut rng, [3, 1]);
    let triplet2 = vector(&mut rng, [3, 1]);
    let singlet = vector(&mut rng, [2, 2]);
    for (label, bra, ket) in [
        ("random (3,1)-(2,2) flip", &triplet, &singlet),
        ("random (3,1)-(3,1) difference", &triplet, &triplet2),
    ] {
        let inputs = Inputs {
            orbitals: orbitals.clone(),
            nao,
            ncore,
            h: h.clone(),
            bra: bra.clone(),
            ket: ket.clone(),
        };
        check_partials(label, &inputs, &mut rng);
    }
    println!("random: {:.3} s", started.elapsed().as_secs_f64());
}

#[test]
fn partials_match_differences_on_formaldehyde() {
    let started = Instant::now();
    let name = "formaldehyde";
    let meta: Value = molecules::read_json(&format!("spin_states/{name}.json")).unwrap();
    let int = |key: &str| usize::try_from(meta[key].as_u64().unwrap()).unwrap();
    let (nao, ncore, ncas) = (int("nao"), int("ncore"), int("ncas"));
    let read = |file: &str| {
        molecules::read_reference(&format!("spin_states/{name}_{file}"))
            .unwrap()
            .data
    };
    let state = |label: &str| {
        let entry = meta["states"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["label"] == label)
            .unwrap();
        let nelec = [0, 1].map(|k| usize::try_from(entry["nelec"][k].as_u64().unwrap()).unwrap());
        CiVector::new(ncas, nelec, read(&format!("ci_{label}"))).unwrap()
    };

    // C: the committed active orbitals, completed S-orthonormally.
    let test = molecules::load(name).unwrap();
    let basis = test.basis(Contraction::Contracted).unwrap();
    assert_eq!(basis.nao_sphe() as usize, nao);
    let s = unpack_lower(nao, &overlap(&basis));
    let active = read("mo_active");
    // X = (1 − C_a C_aᵀ S), then X (Xᵀ S X)^(−1/2) over its nonzero part.
    let sca = product(&s, &active, nao, nao);
    let mut x = vec![0.0; nao * nao];
    (0..nao).for_each(|i| x[i + nao * i] = 1.0);
    for nu in 0..nao {
        for p in 0..ncas {
            let w = sca[nu + nao * p];
            for mu in 0..nao {
                x[mu + nao * nu] -= active[mu + nao * p] * w;
            }
        }
    }
    let xt: Vec<f64> = (0..nao * nao)
        .map(|k| x[k / nao + nao * (k % nao)])
        .collect();
    let metric = product(&xt, &product(&s, &x, nao, nao), nao, nao);
    let (values, vectors) = eigh(&metric, nao).unwrap();
    let rest = nao - ncas;
    let mut complement = vec![0.0; nao * rest];
    for (col, j) in (ncas..nao).enumerate() {
        let scale = values[j].sqrt().recip();
        let u = &vectors[nao * j..nao * (j + 1)];
        for mu in 0..nao {
            complement[mu + nao * col] = scale * dot(&xt[nao * mu..nao * (mu + 1)], u);
        }
    }
    let mut orbitals = complement[..nao * ncore].to_vec();
    orbitals.extend_from_slice(&active);
    orbitals.extend_from_slice(&complement[nao * ncore..]);
    // Cᵀ S C = 1.
    let ctsc = product(
        &(0..nao * nao)
            .map(|k| orbitals[k / nao + nao * (k % nao)])
            .collect::<Vec<_>>(),
        &product(&s, &orbitals, nao, nao),
        nao,
        nao,
    );
    let off = (0..nao * nao)
        .map(|k| (ctsc[k] - f64::from(u8::from(k % (nao + 1) == 0))).abs())
        .fold(0.0, f64::max);
    println!("{name}: |Cᵀ S C − 1| {off:.2e}");
    assert!(
        off < 1e-10,
        "{name}: the completed orbitals are S-orthonormal"
    );

    let h = ["x", "y", "z"].map(|k| read(&format!("pnucxp_h{k}_ao")));
    let mut rng = ChaCha8Rng::seed_from_u64(5643);
    let (s0, t1, t2) = (state("singlet0"), state("triplet0"), state("triplet1"));
    for (label, bra, ket) in [
        ("formaldehyde (S0, T1) flip", &s0, &t1),
        ("formaldehyde (T1, T2) difference", &t1, &t2),
    ] {
        let inputs = Inputs {
            orbitals: orbitals.clone(),
            nao,
            ncore,
            h: h.clone(),
            bra: bra.clone(),
            ket: ket.clone(),
        };
        check_partials(label, &inputs, &mut rng);
    }
    println!("{name}: {:.3} s", started.elapsed().as_secs_f64());
}
