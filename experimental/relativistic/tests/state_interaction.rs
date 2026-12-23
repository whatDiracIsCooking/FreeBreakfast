//! `fb_relativistic::state_interaction` (#5648): `diag(E_I) + H^SO` over
//! every sublevel, `H^SO` from `soc::matrix` (Wigner–Eckart over
//! `spin_rdm`'s high-spin densities), held against #5639's brute force
//! (`reference/spin_states.py`: the spin-free Hamiltonian and `H^SO`
//! applied as explicit operators to every sublevel's Fock vector) for
//! every case it wrote, under both of its operators: the seeded random
//! active triple (`random`) and the one-electron Breit–Pauli one
//! (`pnucxp`), each taken as the generator's committed active matrices.
//!
//! - The matrix element by element (the sublevels share the generator's
//!   Condon–Shortley phase, so no phase is left to remove) and the levels,
//!   within 1e-10 hartree, absolute, on the totals.
//! - Kramers: every level of Br and I doubly degenerate to 1e-12 hartree.
//! - With `H^SO = 0` the levels are the spin-free energies, each repeated
//!   2S + 1 times, exactly.
//!
//! It prints the `pnucxp` levels `notes/state_interaction.md` records.

use fb_relativistic::molecules;
use fb_relativistic::soc::{c64, matrix};
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use fb_relativistic::state_interaction::{StateInteraction, p_splitting};
use serde_json::Value;

/// Every case #5639's generator writes a sublevel matrix for.
const CASES: [&str; 14] = [
    "formaldehyde",
    "thioformaldehyde",
    "br_contracted",
    "br_uncontracted",
    "br_x2c-svpall_contracted",
    "br_x2c-svpall_uncontracted",
    "i_x2c-svpall_contracted",
    "i_x2c-svpall_uncontracted",
    "hbr_contracted",
    "hbr_uncontracted",
    "hbr_x2c-svpall_contracted",
    "hbr_x2c-svpall_uncontracted",
    "hi_x2c-svpall_contracted",
    "hi_x2c-svpall_uncontracted",
];
const OPERATORS: [&str; 2] = ["random", "pnucxp"];
const BAR: f64 = 1e-10;
const KRAMERS_BAR: f64 = 1e-12;
/// Hartree to cm⁻¹ (CODATA 2018, PySCF's `HARTREE2WAVENUMBER`).
const HARTREE_TO_CM: f64 = 219_474.631_370_2;

/// One case's spin-free states, at high spin, and its reference reader.
struct Case {
    name: &'static str,
    stem: String,
    labels: Vec<String>,
    energies: Vec<f64>,
    multiplicity: Vec<usize>,
    vectors: Vec<CiVector>,
}

impl Case {
    fn load(name: &'static str) -> Self {
        let meta: Value = molecules::read_json(&format!("spin_states/{name}.json")).unwrap();
        let ncas = usize::try_from(meta["ncas"].as_u64().unwrap()).unwrap();
        let stem = format!("spin_states/{name}");
        let (mut labels, mut energies, mut multiplicity, mut vectors) =
            (vec![], vec![], vec![], vec![]);
        for state in meta["states"].as_array().unwrap() {
            let label = state["label"].as_str().unwrap().to_owned();
            let two_s = (2.0 * state["S"].as_f64().unwrap()).round();
            let nelec =
                [0, 1].map(|k| usize::try_from(state["nelec"][k].as_u64().unwrap()).unwrap());
            let c = molecules::read_reference(&format!("{stem}_ci_{label}")).unwrap();
            vectors.push(CiVector::new(ncas, nelec, c.data).unwrap());
            multiplicity.push(two_s as usize + 1);
            energies.push(state["energy"].as_f64().unwrap());
            labels.push(label);
        }
        Self {
            name,
            stem,
            labels,
            energies,
            multiplicity,
            vectors,
        }
    }

    fn read(&self, file: &str) -> Vec<f64> {
        molecules::read_reference(&format!("{}_{file}", self.stem))
            .unwrap()
            .data
    }

    fn dim(&self) -> usize {
        self.multiplicity.iter().sum()
    }

    /// `soc::matrix` of the generator's active triple of `op`.
    fn hso(&self, op: &str) -> Vec<c64> {
        let h = ["x", "y", "z"].map(|k| self.read(&format!("{op}_h{k}_active")));
        matrix(&h, &self.multiplicity, |i, j| {
            let (bra, ket) = (&self.vectors[i], &self.vectors[j]);
            if self.multiplicity[i] == self.multiplicity[j] {
                spin_densities(bra, ket).difference
            } else {
                spin_flip_density(bra, ket)
            }
        })
    }

    fn reference(&self, op: &str) -> Vec<c64> {
        let re = self.read(&format!("{op}_so_matrix_re"));
        let im = self.read(&format!("{op}_so_matrix_im"));
        re.iter().zip(&im).map(|(&r, &i)| c64::new(r, i)).collect()
    }

    fn is_atom(&self) -> bool {
        self.name.starts_with("br_") || self.name.starts_with("i_")
    }
}

fn to_cm(values: impl IntoIterator<Item = f64>) -> String {
    values
        .into_iter()
        .map(|v| format!("{:.1}", v * HARTREE_TO_CM))
        .collect::<Vec<_>>()
        .join(", ")
}

#[test]
fn levels_match_the_brute_force() {
    let (mut worst_matrix, mut worst_levels, mut worst_kramers) = (0.0_f64, 0.0_f64, 0.0_f64);
    for name in CASES {
        let case = Case::load(name);
        let dim = case.dim();
        for op in OPERATORS {
            let hso = case.hso(op);
            let si = StateInteraction::new(&case.energies, &case.multiplicity, &hso).unwrap();

            // The matrix: diag(E_I) + H^SO against the brute force's.
            let want = case.reference(op);
            assert_eq!(want.len(), dim * dim, "{name} {op}: sublevels");
            let mut full = hso.clone();
            let mut a = 0;
            for (&e, &m) in case.energies.iter().zip(&case.multiplicity) {
                for _ in 0..m {
                    full[a + dim * a] += c64::new(e, 0.0);
                    a += 1;
                }
            }
            let matrix_error = full
                .iter()
                .zip(&want)
                .fold(0.0_f64, |m, (g, w)| m.max((g - w).norm()));
            worst_matrix = worst_matrix.max(matrix_error);
            assert!(matrix_error <= BAR, "{name} {op} matrix: {matrix_error:e}");

            // The levels.
            let want = case.read(&format!("{op}_so_levels"));
            let error = si
                .levels()
                .iter()
                .zip(&want)
                .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
            worst_levels = worst_levels.max(error);
            println!("{name} {op}: matrix {matrix_error:.2e}, levels {error:.2e}");
            assert!(error <= BAR, "{name} {op} levels: {error:e}");

            // Every level's weights sum to one.
            let states = case.labels.len();
            for k in 0..dim {
                let sum: f64 = si.weights()[states * k..states * (k + 1)].iter().sum();
                assert!((sum - 1.0).abs() <= 1e-12, "{name} {op} level {k}: {sum}");
            }

            if case.is_atom() {
                for pair in si.levels().chunks(2) {
                    let gap = pair[1] - pair[0];
                    worst_kramers = worst_kramers.max(gap);
                    assert!(gap <= KRAMERS_BAR, "{name} {op} Kramers: {gap:e}");
                }
            }
            if op == "pnucxp" {
                report(&case, &si);
            }
        }
    }
    println!(
        "worst: matrix {worst_matrix:.2e}, levels {worst_levels:.2e}, Kramers {worst_kramers:.2e}"
    );
}

/// The `pnucxp` levels for the notes.
fn report(case: &Case, si: &StateInteraction) {
    let name = case.name;
    let levels = si.levels();
    let lowest = levels[0];
    if case.is_atom() {
        println!(
            "{name} pnucxp: 2P1/2 - 2P3/2 = {:.2} cm-1",
            p_splitting(levels) * HARTREE_TO_CM
        );
        return;
    }
    println!(
        "{name} pnucxp: levels - lowest (cm-1): {}",
        to_cm(levels.iter().map(|e| e - lowest))
    );
    let states = case.labels.len();
    let triplet_weight = |k: usize| -> f64 {
        (0..states)
            .filter(|&i| case.multiplicity[i] == 3)
            .map(|i| si.weights()[i + states * k])
            .sum()
    };
    println!(
        "{name} pnucxp: each level's triplet weight: {}",
        (0..levels.len())
            .map(|k| format!("{:.4}", triplet_weight(k)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    if name.starts_with('h') {
        return;
    }
    // A carbonyl's triplets are apart: each one's three levels are those
    // with the most weight on it, and their spread its zero-field splitting.
    for (i, label) in case.labels.iter().enumerate() {
        if case.multiplicity[i] != 3 {
            continue;
        }
        let mut order: Vec<usize> = (0..levels.len()).collect();
        order.sort_by(|&a, &b| {
            si.weights()[i + states * b].total_cmp(&si.weights()[i + states * a])
        });
        let mut own: Vec<f64> = order[..3].iter().map(|&k| levels[k]).collect();
        own.sort_by(f64::total_cmp);
        println!(
            "{name} pnucxp: {label} (E_sf {:.2} cm-1 above the lowest level): sublevels {} cm-1 above its lowest",
            (case.energies[i] - lowest) * HARTREE_TO_CM,
            own.iter()
                .map(|e| format!("{:.4}", (e - own[0]) * HARTREE_TO_CM))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
}

#[test]
fn without_coupling_the_levels_are_the_spin_free_energies() {
    for name in CASES {
        let case = Case::load(name);
        let dim = case.dim();
        let zero = vec![c64::new(0.0, 0.0); dim * dim];
        let si = StateInteraction::new(&case.energies, &case.multiplicity, &zero).unwrap();
        let mut want: Vec<f64> = case
            .energies
            .iter()
            .zip(&case.multiplicity)
            .flat_map(|(&e, &m)| std::iter::repeat_n(e, m))
            .collect();
        want.sort_by(f64::total_cmp);
        assert_eq!(si.levels(), want.as_slice(), "{name}");
    }
}
