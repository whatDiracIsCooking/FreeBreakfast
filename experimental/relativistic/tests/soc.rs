//! `fb_relativistic::soc` (#5457): the spin-orbit matrix over every
//! sublevel of formaldehyde's and thioformaldehyde's CASCI(4,3) states
//! (two singlets, two triplets: 8 sublevels), built by Wigner–Eckart from
//! the high-spin densities of `spin_rdm`, held against
//! `reference/spin_states.py`'s brute force (every element an explicit
//! operator applied in the full Fock space, no Clebsch–Gordan coefficient).
//!
//! - **Seeded random operator** (`random`): the generator's own active
//!   triple, so the algebra alone is tested; every element and every
//!   SOC_IJ within 1e-12, absolute. This is what proves the
//!   Clebsch–Gordan factors and phases.
//! - **One-electron Breit–Pauli** (`pnucxp`): `(α²/2) pV×p` from `pvp`,
//!   bare charges, in the generator's active orbitals, against the same
//!   matrix from PySCF's `int1e_pnucxp`; within 1e-10 of the largest
//!   element (`pvp`'s bar), the AO triple and the matrix both.

use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::soc::{active, breit_pauli, c64, matrix, norms, nuclear_charges};
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use serde_json::Value;

const CASES: [&str; 2] = ["formaldehyde", "thioformaldehyde"];
const NCAS: usize = 3;
const EXACT_BAR: f64 = 1e-12;
const PVP_BAR: f64 = 1e-10;
/// Hartree to cm⁻¹ (CODATA 2018, PySCF's `HARTREE2WAVENUMBER`).
const HARTREE_TO_CM: f64 = 219_474.631_370_2;

/// One case's states, high spin, and its reference reader.
struct Case {
    stem: String,
    labels: Vec<String>,
    multiplicity: Vec<usize>,
    vectors: Vec<CiVector>,
}

impl Case {
    fn load(name: &str) -> Self {
        let meta: Value = molecules::read_json(&format!("spin_states/{name}.json")).unwrap();
        let stem = format!("spin_states/{name}");
        let (mut labels, mut multiplicity, mut vectors) = (vec![], vec![], vec![]);
        for state in meta["states"].as_array().unwrap() {
            let label = state["label"].as_str().unwrap().to_owned();
            let s = usize::try_from(state["S"].as_u64().unwrap()).unwrap();
            let nelec =
                [0, 1].map(|k| usize::try_from(state["nelec"][k].as_u64().unwrap()).unwrap());
            let c = molecules::read_reference(&format!("{stem}_ci_{label}")).unwrap();
            vectors.push(CiVector::new(NCAS, nelec, c.data).unwrap());
            multiplicity.push(2 * s + 1);
            labels.push(label);
        }
        Self {
            stem,
            labels,
            multiplicity,
            vectors,
        }
    }

    fn read(&self, file: &str) -> Vec<f64> {
        molecules::read_reference(&format!("{}_{file}", self.stem))
            .unwrap()
            .data
    }

    /// The Wigner–Eckart matrix of `h`, the densities from `spin_rdm`.
    fn matrix(&self, h: &[Vec<f64>; 3]) -> Vec<c64> {
        matrix(h, &self.multiplicity, |i, j| {
            let (bra, ket) = (&self.vectors[i], &self.vectors[j]);
            if self.multiplicity[i] == self.multiplicity[j] {
                spin_densities(bra, ket).difference
            } else {
                spin_flip_density(bra, ket)
            }
        })
    }

    /// The generator's `H^SO` of `op`.
    fn reference(&self, op: &str) -> Vec<c64> {
        let re = self.read(&format!("{op}_hso_re"));
        let im = self.read(&format!("{op}_hso_im"));
        re.iter().zip(&im).map(|(&r, &i)| c64::new(r, i)).collect()
    }
}

fn largest_difference(got: &[c64], want: &[c64]) -> f64 {
    got.iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).norm()))
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
fn random_operator_matches_the_brute_force_exactly() {
    for name in CASES {
        let case = Case::load(name);
        let h = ["x", "y", "z"].map(|k| case.read(&format!("random_h{k}_active")));
        let got = case.matrix(&h);
        let want = case.reference("random");
        assert_eq!(got.len(), want.len(), "{name}: 8 × 8");
        let error = largest_difference(&got, &want);
        println!(
            "{name} random: H^SO {error:.2e} (of {:.2e})",
            largest(want.iter().map(|w| w.norm()))
        );
        assert!(error <= EXACT_BAR, "{name} random H^SO: {error:e}");

        let soc = norms(&got, &case.multiplicity);
        let want_soc = case.read("random_soc");
        let error = largest(soc.iter().zip(&want_soc).map(|(a, b)| a - b));
        println!("{name} random: SOC_IJ {error:.2e}");
        assert!(error <= EXACT_BAR, "{name} random SOC_IJ: {error:e}");

        // `active` from the AO triple and the generator's orbitals.
        let nao = usize::try_from(
            molecules::read_json(&format!("spin_states/{name}.json")).unwrap()["nao"]
                .as_u64()
                .unwrap(),
        )
        .unwrap();
        let c = case.read("mo_active");
        let h_ao = ["x", "y", "z"].map(|k| case.read(&format!("random_h{k}_ao")));
        let transformed = active(&h_ao, &c, nao);
        let error = largest(
            transformed
                .iter()
                .zip(&h)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y)),
        ) / largest(h.iter().flatten().copied());
        println!("{name} random: Cᵀ h C {error:.2e} relative");
        assert!(error <= EXACT_BAR, "{name} active transform: {error:e}");
    }
}

#[test]
fn breit_pauli_matches_pyscf_pnucxp() {
    let light_speed = molecules::light_speed().unwrap();
    for name in CASES {
        let case = Case::load(name);
        let test = molecules::load(name).unwrap();
        let basis = test.basis(Contraction::Contracted).unwrap();
        let nao = basis.nao_sphe() as usize;
        let h_ao = breit_pauli(&basis, &nuclear_charges(&test.molecule, &[]), light_speed);

        for (k, got) in ["x", "y", "z"].iter().zip(&h_ao) {
            let want = case.read(&format!("pnucxp_h{k}_ao"));
            assert_eq!(want.len(), nao * nao);
            let error =
                largest(got.iter().zip(&want).map(|(a, b)| a - b)) / largest(want.iter().copied());
            println!("{name} pnucxp: h^{k} AO {error:.2e} relative");
            assert!(error <= PVP_BAR, "{name} h^{k} AO: {error:e}");
        }

        let h = active(&h_ao, &case.read("mo_active"), nao);
        let got = case.matrix(&h);
        let want = case.reference("pnucxp");
        let scale = largest(want.iter().map(|w| w.norm()));
        let error = largest_difference(&got, &want) / scale;
        println!("{name} pnucxp: H^SO {error:.2e} relative (largest {scale:.3e} Eh)");
        assert!(error <= PVP_BAR, "{name} pnucxp H^SO: {error:e}");

        let soc = norms(&got, &case.multiplicity);
        let want_soc = case.read("pnucxp_soc");
        let error = largest(soc.iter().zip(&want_soc).map(|(a, b)| a - b))
            / largest(want_soc.iter().copied());
        println!("{name} pnucxp: SOC_IJ {error:.2e} relative");
        assert!(error <= PVP_BAR, "{name} pnucxp SOC_IJ: {error:e}");
        let states = case.labels.len();
        for (i, bra) in case.labels.iter().enumerate() {
            for (j, ket) in case.labels.iter().enumerate().skip(i + 1) {
                let v = soc[i + states * j] * HARTREE_TO_CM;
                if v > 0.0 {
                    println!("{name} SOC({bra}, {ket}) = {v:.4} cm-1");
                }
            }
        }
    }
}
