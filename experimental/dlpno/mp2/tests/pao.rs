//! `pao` on the goldens (#5526): the PAOs are orthogonal to every occupied
//! orbital and S-normalized; in the full domain their quasi-canonical form
//! is the canonical virtual space, its energies the golden's virtual ε; in
//! seeded random sub-domains of butane the transformation is orthonormal
//! and diagonalizes the Fock block.
//!
//! The bars, by the issue: `C_occᵀ S P̃ = 0` at 1e-10 (the golden C's
//! orthonormality error carried through, the same bar as `tests/goldens.rs`'s
//! `CᵀSC = 1`); `diag S̃ = 1` at 1e-12 (the normalization's rounding);
//! the energies at 1e-9, the golden SCF's tolerance; the transformed overlap
//! and Fock at 1e-10.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{self, Golden};
use fb_dlpno_mp2::pao::{Domain, Paos, ao_atoms};
use fb_dlpno_mp2::thresholds::Thresholds;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const ORTHOGONAL_BAR: f64 = 1e-10;
const NORM_BAR: f64 = 1e-12;
const ENERGY_BAR: f64 = 1e-9;
const TRANSFORMED_BAR: f64 = 1e-10;

fn paos(name: &str) -> (Golden, Paos, usize) {
    let test = molecules::load(name).unwrap();
    let golden = test.golden().unwrap();
    let atoms = ao_atoms(&test.basis().unwrap());
    let paos = Paos::new(
        &golden.s,
        &golden.c,
        &golden.mo_energy,
        golden.n_occupied,
        atoms,
    )
    .unwrap();
    (golden, paos, test.molecule.natoms() as usize)
}

/// The domain block of S̃ and F̃ transformed: `max |Tᵀ S̃ T − 1|` and
/// `max |Tᵀ F̃ T − diag(ε)|`.
fn transformed_errors(paos: &Paos, domain: &Domain) -> (f64, f64) {
    let d = domain.paos.len();
    let k = domain.len();
    let block = |full: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(d * d);
        for &nu in &domain.paos {
            out.extend(domain.paos.iter().map(|&mu| full[mu + nu * paos.nao]));
        }
        out
    };
    let sandwich = |m: &[f64]| {
        let mt = matmul(m, (d, d), false, &domain.transform, (d, k), false);
        matmul(&domain.transform, (d, k), true, &mt, (d, k), false)
    };
    let s = sandwich(&block(&paos.overlap));
    let f = sandwich(&block(&paos.fock));
    let mut s_error = 0.0_f64;
    let mut f_error = 0.0_f64;
    for b in 0..k {
        for a in 0..k {
            let (s_want, f_want) = if a == b {
                (1.0, domain.energies[a])
            } else {
                (0.0, 0.0)
            };
            s_error = s_error.max((s[a + b * k] - s_want).abs());
            f_error = f_error.max((f[a + b * k] - f_want).abs());
        }
    }
    (s_error, f_error)
}

#[test]
fn paos_are_orthogonal_to_the_occupied_space_and_normalized() {
    for name in ["h2o", "butane"] {
        let (golden, paos, _) = paos(name);
        let (n, o) = (golden.nao, golden.n_occupied);
        let sp = matmul(&golden.s, (n, n), false, &paos.coefficients, (n, n), false);
        let csp = matmul(golden.occupied(), (n, o), true, &sp, (n, n), false);
        let orthogonal = csp.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let norm = (0..n).fold(0.0_f64, |m, mu| {
            m.max((paos.overlap[mu * (n + 1)] - 1.0).abs())
        });
        println!("{name:7} max |C_occᵀ S P̃| {orthogonal:.2e}  max |S̃_μμ − 1| {norm:.2e}");
        assert!(orthogonal <= ORTHOGONAL_BAR, "{name}: {orthogonal:e}");
        assert!(norm <= NORM_BAR, "{name}: {norm:e}");
    }
}

#[test]
fn the_full_domain_is_the_canonical_virtual_space() {
    let s_cut = Thresholds::default().s_cut;
    for name in ["h2o", "butane"] {
        let (golden, paos, natoms) = paos(name);
        let every: Vec<usize> = (0..natoms).collect();
        let domain = paos.domain(&every, s_cut).unwrap();
        assert_eq!(domain.paos.len(), golden.nao, "{name}");
        assert_eq!(domain.len(), golden.n_virtual(), "{name}");
        let energy = domain
            .energies
            .iter()
            .zip(golden.virtual_energies())
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let (s_error, f_error) = transformed_errors(&paos, &domain);
        println!(
            "{name:7} {} of {} PAOs  max |ε − ε_virt| {energy:.2e}  \
             max |TᵀS̃T − 1| {s_error:.2e}  max |TᵀF̃T − ε| {f_error:.2e}",
            domain.len(),
            golden.nao
        );
        assert!(energy <= ENERGY_BAR, "{name}: {energy:e}");
        assert!(s_error <= TRANSFORMED_BAR, "{name}: {s_error:e}");
        assert!(f_error <= TRANSFORMED_BAR, "{name}: {f_error:e}");
    }
}

#[test]
fn sub_domains_of_butane_are_orthonormal_and_quasi_canonical() {
    let s_cut = Thresholds::default().s_cut;
    let (_, paos, natoms) = paos("butane");
    let mut rng = XorShiftRng::seed_from_u64(5526);
    let mut worst = (0.0_f64, 0.0_f64);
    for case in 0..24 {
        let size = rng.random_range(1..natoms);
        let mut atoms: Vec<usize> = (0..natoms).collect();
        // A partial Fisher–Yates shuffle: the first `size` are the subset.
        for k in 0..size {
            let pick = rng.random_range(k..natoms);
            atoms.swap(k, pick);
        }
        atoms.truncate(size);
        let domain = paos.domain(&atoms, s_cut).unwrap();
        assert_eq!(domain.paos, paos.on_atoms(&atoms), "case {case}");
        assert!(
            domain.len() <= domain.paos.len(),
            "case {case}: {} of {}",
            domain.len(),
            domain.paos.len()
        );
        assert!(
            domain.energies.windows(2).all(|w| w[0] <= w[1]),
            "case {case}"
        );
        let (s_error, f_error) = transformed_errors(&paos, &domain);
        println!(
            "case {case:2}: {size:2} atoms, {:3} of {:3} PAOs  \
             max |TᵀS̃T − 1| {s_error:.2e}  max |TᵀF̃T − ε| {f_error:.2e}",
            domain.len(),
            domain.paos.len()
        );
        assert!(s_error <= TRANSFORMED_BAR, "case {case}: {s_error:e}");
        assert!(f_error <= TRANSFORMED_BAR, "case {case}: {f_error:e}");
        worst = (worst.0.max(s_error), worst.1.max(f_error));
    }
    println!("worst: overlap {:.2e}, Fock {:.2e}", worst.0, worst.1);
}
