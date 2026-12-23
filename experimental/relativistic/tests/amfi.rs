//! `fb_relativistic::amfi` (#5459) against `reference/amfi.py` and the
//! `amfi` operator of `reference/spin_states.py`.
//!
//! - **The block at a seeded random symmetric D** (`random`): the atoms O,
//!   S and Br in contracted cc-pVDZ, `(α²/2) [J − 3/2 (K1 + K2)]` against
//!   PySCF's `int2e_p1vxp1` on the isolated atom contracted in numpy;
//!   within 1e-10 of the reference's largest element, `so2e`'s bar.
//! - **The block at the tree's atomic density** (`atomic`): the same, D the
//!   baked SAD stamp `fb_io::sad` compiles in, which the generator reads as
//!   the same `data/sad/cc-pVDZ/<Z>.npy`; 1e-10.
//! - **The SOC through `soc`**: formaldehyde and thioformaldehyde, the AMFI
//!   AO triple from [`operator`], transformed by `soc::active` and coupled
//!   by `soc::matrix` in `spin_states`' CASCI(4,3) states, against the
//!   generator's brute force over the same triple rebuilt from PySCF
//!   integrals; the AO triple, the 8 × 8 matrix and every SOC_IJ within
//!   1e-8 of the reference's largest.

use std::time::Instant;

use fb_relativistic::amfi::{block, operator};
use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::soc::{active, c64, matrix, norms};
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use serde_json::Value;

const ATOMS: [&str; 3] = ["o", "s", "br"];
const AXES: [&str; 3] = ["x", "y", "z"];
const BLOCK_BAR: f64 = 1e-10;
const SOC_BAR: f64 = 1e-8;
const CASES: [&str; 2] = ["formaldehyde", "thioformaldehyde"];
const NCAS: usize = 3;
/// Hartree to cm⁻¹ (CODATA 2018, PySCF's `HARTREE2WAVENUMBER`).
const HARTREE_TO_CM: f64 = 219_474.631_370_2;

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// One atom's block at `density` against `amfi/<name>_<label>_h2e`.
fn check_block(name: &str, label: &str, density: &[f64]) {
    let test = molecules::load(name).unwrap();
    let basis = test.basis(Contraction::Contracted).unwrap();
    let n = basis.nao_sphe() as usize;
    assert_eq!(density.len(), n * n, "{name} {label}: D is n × n");
    let c = molecules::light_speed().unwrap();
    let start = Instant::now();
    let got = block(basis.shells(), density, c);
    let seconds = start.elapsed().as_secs_f64();
    let file = format!("amfi/{name}_{label}_h2e");
    let want = molecules::read_reference(&file).unwrap();
    assert_eq!(want.shape, [n, n, 3], "{file}");
    for (k, axis) in AXES.iter().enumerate() {
        let want = &want.data[k * n * n..(k + 1) * n * n];
        let error = largest(got[k].iter().zip(want).map(|(a, b)| a - b)) / largest(want.to_vec());
        let anti = largest((0..n * n).map(|ij| got[k][ij] + got[k][(ij / n) + n * (ij % n)]))
            / largest(want.to_vec());
        println!("{file}_{axis} n {n:2}  {error:.2e}  antisymmetry {anti:.1e}  ({seconds:.2} s)");
        assert!(
            error <= BLOCK_BAR,
            "{file} {axis}: {error:e} of the largest"
        );
        assert!(anti <= BLOCK_BAR, "{file} {axis}: antisymmetry {anti:e}");
    }
}

#[test]
fn block_at_random_density_matches_pyscf() {
    for name in ATOMS {
        let d = molecules::read_reference(&format!("amfi/{name}_random_density")).unwrap();
        check_block(name, "random", &d.data);
    }
}

#[test]
fn block_at_atomic_density_matches_pyscf() {
    for name in ATOMS {
        let test = molecules::load(name).unwrap();
        let z = i32::from(test.molecule.atoms()[0].element.z());
        let d = fb_io::sad::builtin_sad_density(&test.basis_name, z).unwrap();
        check_block(name, "atomic", &d);
    }
}

/// One case's states, high spin, and its reference reader (as `tests/soc.rs`).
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
}

#[test]
fn soc_with_amfi_matches_the_brute_force() {
    let light_speed = molecules::light_speed().unwrap();
    for name in CASES {
        let case = Case::load(name);
        let test = molecules::load(name).unwrap();
        let basis = test.basis(Contraction::Contracted).unwrap();
        let nao = basis.nao_sphe() as usize;
        let start = Instant::now();
        let h_ao = operator(&basis, &test.molecule, light_speed).unwrap();
        let seconds = start.elapsed().as_secs_f64();

        for (axis, got) in AXES.iter().zip(&h_ao) {
            let want = case.read(&format!("amfi_h{axis}_ao"));
            assert_eq!(want.len(), nao * nao);
            let error =
                largest(got.iter().zip(&want).map(|(a, b)| a - b)) / largest(want.iter().copied());
            println!("{name} amfi: h^{axis} AO {error:.2e} relative ({seconds:.2} s)");
            assert!(error <= SOC_BAR, "{name} h^{axis} AO: {error:e}");
        }

        let h = active(&h_ao, &case.read("mo_active"), nao);
        let got = case.matrix(&h);
        let re = case.read("amfi_hso_re");
        let im = case.read("amfi_hso_im");
        let want: Vec<c64> = re.iter().zip(&im).map(|(&r, &i)| c64::new(r, i)).collect();
        let scale = largest(want.iter().map(|w| w.norm()));
        let error = largest(got.iter().zip(&want).map(|(g, w)| (g - w).norm())) / scale;
        println!("{name} amfi: H^SO {error:.2e} relative (largest {scale:.3e} Eh)");
        assert!(error <= SOC_BAR, "{name} amfi H^SO: {error:e}");

        let soc = norms(&got, &case.multiplicity);
        let want_soc = case.read("amfi_soc");
        let bare = case.read("pnucxp_soc");
        let scale = largest(want_soc.iter().copied());
        let states = case.labels.len();
        for (i, bra) in case.labels.iter().enumerate() {
            for (j, ket) in case.labels.iter().enumerate().skip(i + 1) {
                let at = i + states * j;
                let error = (soc[at] - want_soc[at]).abs() / scale;
                let (v, one) = (soc[at] * HARTREE_TO_CM, bare[at] * HARTREE_TO_CM);
                let ratio = if one > 1e-6 { v / one } else { f64::NAN };
                println!(
                    "{name} SOC({bra}, {ket}) = {v:.4} cm-1 (one-electron {one:.4}, ratio \
                     {ratio:.4}), {error:.2e} relative"
                );
                assert!(error <= SOC_BAR, "{name} SOC({bra}, {ket}): {error:e}");
            }
        }
    }
}
