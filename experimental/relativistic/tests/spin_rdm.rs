//! `fb_relativistic::spin_rdm` (#5454): the spin-summed, spin-difference
//! and spin-flip transition densities from the CI vectors
//! `reference/spin_states.py` (#5450) dumps, held against its brute-force
//! densities (Jordan–Wigner operators applied in the full Fock space, the
//! summed one tied there to `pyscf.fci`'s `trans_rdm1` and the flip to
//! `addons.cre_a`/`des_b`).
//!
//! Two inputs: every state pair of formaldehyde's and thioformaldehyde's
//! CASCI(4,3) states (singlets at M_S = 0, triplets at M_S = 1), and a
//! seeded random pair of normalized vectors in each of the CAS(6,6)
//! sectors (3,3) and (4,2), which no spin or spatial symmetry can hide a
//! phase error behind. The bar is 1e-12, absolute, on every element: the
//! algebra is exact, so it is rounding.

use fb_relativistic::molecules;
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density, strings};
use serde_json::Value;

const BAR: f64 = 1e-12;
const CASES: [&str; 2] = ["formaldehyde", "thioformaldehyde"];

/// `max |got − want|`, after checking the reference is `n × n`.
fn error(got: &[f64], file: &str, n: usize) -> f64 {
    let want = molecules::read_reference(&format!("spin_states/{file}")).unwrap();
    assert_eq!(want.shape, [n, n], "{file}");
    got.iter()
        .zip(&want.data)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()))
}

/// `c_<label>` of `stem`, in sector `nelec`, its shape checked.
fn vector(stem: &str, label: &str, norb: usize, nelec: [usize; 2]) -> CiVector {
    let file = format!("spin_states/{stem}_ci_{label}");
    let c = molecules::read_reference(&file).unwrap();
    assert_eq!(c.shape.len(), 2, "{file}");
    assert_eq!(
        [c.shape[0], c.shape[1]],
        [strings(norb, nelec[0]).len(), strings(norb, nelec[1]).len()],
        "{file}"
    );
    CiVector::new(norb, nelec, c.data).unwrap()
}

fn as_usize(v: &Value) -> usize {
    usize::try_from(v.as_u64().unwrap()).unwrap()
}

fn nelec(v: &Value) -> [usize; 2] {
    [as_usize(&v["nelec"][0]), as_usize(&v["nelec"][1])]
}

/// Every string list the generator wrote is [`strings`]' list.
fn check_strings(table: &Value, norb: usize) {
    for (k, list) in table["strings"].as_object().unwrap() {
        let want: Vec<u32> = list
            .as_array()
            .unwrap()
            .iter()
            .map(|s| u32::try_from(s.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(
            strings(norb, k.parse().unwrap()),
            want,
            "{k}-electron strings"
        );
    }
}

/// `(worst, file)` kept per kind.
#[derive(Default)]
struct Worst(Vec<(&'static str, f64, String)>);

impl Worst {
    fn record(&mut self, kind: &'static str, err: f64, file: String) {
        println!("{file:48} {err:.2e}");
        match self.0.iter_mut().find(|(k, ..)| *k == kind) {
            Some(entry) if entry.1 < err => (entry.1, entry.2) = (err, file),
            Some(_) => {}
            None => self.0.push((kind, err, file)),
        }
    }

    fn assert(&self) {
        for (kind, err, file) in &self.0 {
            println!("largest {kind}: {err:.2e} ({file})");
            assert!(*err <= BAR, "{kind}: {err:e} at {file}");
        }
    }
}

#[test]
fn state_pairs_match_the_brute_force_densities() {
    let mut worst = Worst::default();
    for case in CASES {
        let table = molecules::read_json(&format!("spin_states/{case}.json")).unwrap();
        let n = as_usize(&table["ncas"]);
        check_strings(&table, n);
        let states = table["states"].as_array().unwrap();
        let ci = |label: &str| {
            let state = states.iter().find(|s| s["label"] == label).unwrap();
            vector(case, label, n, nelec(state))
        };
        let pairs = |kind: &str| -> Vec<(String, String)> {
            table["pairs"][kind]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_str().unwrap().into(), p[1].as_str().unwrap().into()))
                .collect()
        };
        let summed = pairs("summed");
        assert_eq!(summed.len(), 8, "{case}: every same-spin ordered pair");
        for (bra, ket) in &summed {
            let d = spin_densities(&ci(bra), &ci(ket));
            let file = format!("{case}_summed_{bra}_{ket}");
            worst.record("summed", error(&d.summed, &file, n), file);
        }
        let difference = pairs("difference");
        assert_eq!(difference.len(), 4, "{case}: every triplet ordered pair");
        for (bra, ket) in &difference {
            let d = spin_densities(&ci(bra), &ci(ket));
            let file = format!("{case}_difference_{bra}_{ket}");
            worst.record("difference", error(&d.difference, &file, n), file);
        }
        let flip = pairs("flip");
        assert_eq!(flip.len(), 4, "{case}: every triplet–singlet pair");
        for (bra, ket) in &flip {
            let d = spin_flip_density(&ci(bra), &ci(ket));
            let file = format!("{case}_flip_{bra}_{ket}");
            worst.record("flip", error(&d, &file, n), file);
        }
    }
    worst.assert();
}

#[test]
fn random_cas66_pair_matches_the_brute_force_densities() {
    let table = molecules::read_json("spin_states/cas66.json").unwrap();
    let n = as_usize(&table["ncas"]);
    assert_eq!(n, 6);
    check_strings(&table, n);
    let ci = |label: &str| vector("cas66", label, n, nelec(&table["vectors"][label]));
    let (x0, x1, y0, y1) = (ci("x0"), ci("x1"), ci("y0"), ci("y1"));
    assert_eq!((x0.nelec(), y0.nelec()), ([3, 3], [4, 2]));

    let mut worst = Worst::default();
    for (bra, ket, pair) in [(&x0, &x1, "x0_x1"), (&y0, &y1, "y0_y1")] {
        let d = spin_densities(bra, ket);
        let file = format!("cas66_summed_{pair}");
        worst.record("summed", error(&d.summed, &file, n), file);
        let file = format!("cas66_difference_{pair}");
        worst.record("difference", error(&d.difference, &file, n), file);
    }
    let file = "cas66_flip_y0_x0".to_string();
    worst.record("flip", error(&spin_flip_density(&y0, &x0), &file, n), file);
    worst.assert();
}

#[test]
fn a_vector_of_the_wrong_length_is_refused() {
    assert!(CiVector::new(6, [3, 3], vec![0.0; 399]).is_err());
    assert!(CiVector::new(3, [4, 0], vec![0.0; 1]).is_err());
    assert!(CiVector::new(17, [1, 1], vec![0.0; 289]).is_err());
}
