//! The atomic spin-free X2C (#5449) on the atoms O, S and Br of
//! `molecules.json` in cc-pVDZ uncontracted, against PySCF
//! (`reference/atomic.py`):
//!
//! - the closed-form radial S, T, V and `W = p·Vp`, expanded to the AO
//!   block, within 1e-10 of each matrix's largest element of
//!   `int1e_ovlp`, `int1e_kin`, `int1e_nuc` and `int1e_pnucp`;
//! - the expanded `h_X2C` within 1e-8, relative, of `sfx2c1e`'s core
//!   Hamiltonian;
//! - per l, the spectrum of `(h_X2C, S)` equal to the `n_l` positive-energy
//!   eigenvalues of the `2 n_l` problem to 1e-9 relative.

use fb_basis::BasisStamp;
use fb_relativistic::atomic::{AtomicX2c, Nucleus, X2cBlock, atomic_x2c};
use fb_relativistic::linalg::eigh_generalized;
use fb_relativistic::molecules::{self, TestMolecule};

const ATOMS: [&str; 3] = ["o", "s", "br"];
const INTEGRAL_BAR: f64 = 1e-10;
const HAMILTONIAN_BAR: f64 = 1e-8;
const SPECTRUM_BAR: f64 = 1e-9;

/// A block's matrix, as `AtomicX2c::expand` takes it.
type Pick = fn(&X2cBlock) -> &[f64];

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The atom `name`, the uncontracted carried set's shells of its element,
/// and its X2C.
fn atom(name: &str) -> (TestMolecule, AtomicX2c) {
    let test = molecules::load(name).unwrap();
    let stamp: BasisStamp =
        molecules::uncontracted(&fb_io::basis::resolve_basis(&test.basis_name).unwrap());
    let z = i32::from(test.molecule.atoms()[0].element.z());
    let x2c = atomic_x2c(
        z,
        stamp.shells_for(z).unwrap(),
        molecules::light_speed().unwrap(),
        Nucleus::Point,
    )
    .unwrap();
    (test, x2c)
}

fn check(name: &str, label: &str, got: &[f64], n: usize, bar: f64) -> f64 {
    let file = format!("atomic/{name}_{label}");
    let want = molecules::read_reference(&file).unwrap();
    assert_eq!(want.shape, [n, n], "{file}");
    let error = relative_error(got, &want.data);
    println!("{file:20} n {n:3}  {error:.2e}");
    assert!(error <= bar, "{file}: {error:e} of the largest element");
    error
}

#[test]
fn radial_integrals_expand_to_pyscf() {
    let pick: [(&str, Pick); 4] = [
        ("s", |b| &b.radial.s),
        ("t", |b| &b.radial.t),
        ("v", |b| &b.radial.v),
        ("w", |b| &b.radial.w),
    ];
    let mut worst = 0.0_f64;
    for name in ATOMS {
        let (_, x2c) = atom(name);
        for (label, f) in pick {
            worst = worst.max(check(name, label, &x2c.expand(f), x2c.nao(), INTEGRAL_BAR));
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn hamiltonian_matches_pyscf_sfx2c1e() {
    let mut worst = 0.0_f64;
    for name in ATOMS {
        let (_, x2c) = atom(name);
        worst = worst.max(check(
            name,
            "h",
            &x2c.expand(|b| &b.h),
            x2c.nao(),
            HAMILTONIAN_BAR,
        ));
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn hamiltonian_reproduces_the_positive_energy_spectrum() {
    let mut worst = 0.0_f64;
    for name in ATOMS {
        let (_, x2c) = atom(name);
        for block in &x2c.blocks {
            let n = block.radial.len();
            let (values, _) = eigh_generalized(&block.h, &block.radial.s, n).unwrap();
            let error = values
                .iter()
                .zip(&block.energies)
                .map(|(got, want)| (got - want).abs() / want.abs())
                .fold(0.0_f64, f64::max);
            println!(
                "{name:2} l {} n {n:2}  lowest {:.6}  {error:.2e}",
                block.radial.l, block.energies[0]
            );
            assert!(
                error <= SPECTRUM_BAR,
                "{name} l {}: {error:e}",
                block.radial.l
            );
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn expansion_is_identity_on_the_overlap_diagonal() {
    // Each AO is a normalized primitive: the expanded S has a unit
    // diagonal, and an X block is carried into the same positions as S's.
    let (_, x2c) = atom("br");
    let s = x2c.expand(|b| &b.radial.s);
    let n = x2c.nao();
    for mu in 0..n {
        assert!((s[mu + mu * n] - 1.0).abs() < 1e-14, "S[{mu}, {mu}]");
    }
    let x = x2c.expand(|b| &b.x);
    for (k, (&xs, &ss)) in x.iter().zip(&s).enumerate() {
        assert!(
            ss != 0.0 || xs == 0.0,
            "X has an element at {k} where S has none"
        );
    }
}
