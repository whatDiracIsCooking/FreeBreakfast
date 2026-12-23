//! The picture-changed spin-orbit operator (#5460), `x2c_soc`, in cc-pVDZ:
//!
//! - **The nonrelativistic limit**: at `c × 100`, the unscaled operator of
//!   water and H2S equals `soc::breit_pauli`'s `(α²/2) (pV×p)_k` within
//!   1e-3 of its largest element, and within the leading correction's
//!   bound, `max_μ T_μμ / c²` of the uncontracted set at that c.
//! - **The same formula in numpy** (`reference/x2c_soc.py`, from PySCF's
//!   `X`, `R`, `int1e_pnucxp` and contraction): the unscaled operator of
//!   water, H2S and HBr within 1e-8 of its largest element. A weak check
//!   by decision: it proves the plumbing, not the physics.
//! - **The scaling**: Boettger's factor for every `(l_μ, Z_μ, l_ν, Z_ν)` of
//!   HBr against values written out by hand, every scaled element equal to
//!   its factor times the unscaled one, and each scaled matrix
//!   antisymmetric to 1e-13 of its largest element.
//! - **One atom** (Br): the molecular and both atom-diagonal sources agree
//!   to 1e-10 (on one atom they are the same decoupling).
//!
//! The physics numbers of `notes/x2c_soc.md` (Br's ²P splitting estimate,
//! thioformaldehyde's SOC(S₀, T₁)) are printed by `physics_not_gated`.

use fb_basis::BasisStamp;
use fb_basis::molecule::nuclear_charge;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::dlu::Decoupling;
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, Contraction, TestMolecule};
use fb_relativistic::soc::{self, breit_pauli};
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use fb_relativistic::x2c_soc::{Scaling, Source, X2cSoc, snso_factor, x2c_soc};
use serde_json::Value;

const LIMIT_BAR: f64 = 1e-3;
const FORMULA_BAR: f64 = 1e-8;
const ANTISYMMETRY_BAR: f64 = 1e-13;
const ATOM_BAR: f64 = 1e-10;
/// Hartree to cm⁻¹ (CODATA 2018, PySCF's `HARTREE2WAVENUMBER`).
const HARTREE_TO_CM: f64 = 219_474.631_370_2;

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `max_k max |got^k − want^k| / max_k max |want^k|`.
fn relative_error(got: &[Vec<f64>; 3], want: &[Vec<f64>; 3]) -> f64 {
    let worst = largest(
        got.iter()
            .zip(want)
            .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| a - b)),
    );
    worst / largest(want.iter().flatten().copied())
}

fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    let test = molecules::load(name).unwrap();
    let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    (test, stamp)
}

fn operator(name: &str, c: f64, source: Source, scaling: Scaling) -> X2cSoc {
    let (test, stamp) = molecule(name);
    x2c_soc(&stamp, &test.molecule, c, source, scaling).unwrap()
}

#[test]
fn nonrelativistic_limit_is_breit_pauli() {
    let c = 100.0 * molecules::light_speed().unwrap();
    for name in ["water", "h2s"] {
        let (test, stamp) = molecule(name);
        let x2c = x2c_soc(&stamp, &test.molecule, c, Source::Molecular, Scaling::Bare).unwrap();
        let basis = test.basis(Contraction::Contracted).unwrap();
        let want = breit_pauli(&basis, &point_charges(&test.molecule), c);
        let error = relative_error(&x2c.contracted(), &want);
        let loose = &x2c.uncontraction.basis;
        let n = x2c.uncontraction.n_uncontracted;
        let t = unpack_lower(n, &kinetic(loose));
        let t_max = largest((0..n).map(|i| t[i + n * i]));
        let bound = t_max / (c * c);
        println!(
            "{name}: c × 100 vs Breit–Pauli {error:.3e} of the largest element; \
             bound max T / c² = {t_max:.4e} / {:.4e} = {bound:.3e}",
            c * c
        );
        assert!(
            error <= LIMIT_BAR && error <= bound,
            "{name}: {error:e} (bar {LIMIT_BAR:e}, bound {bound:e})"
        );
    }
}

#[test]
fn unscaled_matches_the_numpy_formula() {
    let c = molecules::light_speed().unwrap();
    for name in ["water", "h2s", "hbr"] {
        let got = operator(name, c, Source::Molecular, Scaling::Bare).contracted();
        let want = ["x", "y", "z"].map(|k| {
            molecules::read_reference(&format!("x2c_soc/{name}_h{k}"))
                .unwrap()
                .data
        });
        assert_eq!(got[0].len(), want[0].len(), "{name}: n × n");
        let error = relative_error(&got, &want);
        println!(
            "{name}: vs numpy from PySCF's X, R {error:.2e} of the largest element ({:.3e})",
            largest(want.iter().flatten().copied())
        );
        assert!(error <= FORMULA_BAR, "{name}: {error:e}");
    }
}

/// Each uncontracted AO's `(l, Z)`, read off the placed basis's atom map.
fn labels(x2c: &X2cSoc, test: &TestMolecule) -> Vec<(i32, f64)> {
    let basis = &x2c.uncontraction.basis;
    let mut out = Vec::new();
    for (a, atom) in test.molecule.atoms().iter().enumerate() {
        let a = u32::try_from(a).unwrap();
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        for shell in &basis.shells()[first..first + count] {
            let l = shell.angular_momentum();
            for _ in 0..2 * l + 1 {
                out.push((l, f64::from(nuclear_charge(atom))));
            }
        }
    }
    assert_eq!(out.len(), x2c.uncontraction.n_uncontracted);
    out
}

fn antisymmetry(h: &[f64], n: usize) -> f64 {
    let worst = largest((0..n * n).map(|k| h[k] + h[(k / n) + n * (k % n)]));
    worst / largest(h.iter().copied())
}

#[test]
fn snso_scaling_of_hbr() {
    // By hand, Q = 0, 2, 10 for s, p, d; H (Z = 1) carries s, p and Br
    // (Z = 35) s, p, d in cc-pVDZ. Any s gives 1.
    let table = [
        ((0, 1.0, 0, 1.0), 1.0),
        ((0, 1.0, 1, 1.0), 1.0),
        ((1, 1.0, 1, 1.0), 1.0 - 2.0),
        ((0, 35.0, 0, 35.0), 1.0),
        ((0, 35.0, 1, 35.0), 1.0),
        ((0, 35.0, 2, 35.0), 1.0),
        ((1, 35.0, 1, 35.0), 1.0 - 2.0 / 35.0),
        ((1, 35.0, 2, 35.0), 1.0 - 20.0_f64.sqrt() / 35.0),
        ((2, 35.0, 2, 35.0), 1.0 - 10.0 / 35.0),
        ((0, 1.0, 0, 35.0), 1.0),
        ((0, 1.0, 1, 35.0), 1.0),
        ((0, 1.0, 2, 35.0), 1.0),
        ((1, 1.0, 0, 35.0), 1.0),
        ((1, 1.0, 1, 35.0), 1.0 - 2.0 / 35.0_f64.sqrt()),
        ((1, 1.0, 2, 35.0), 1.0 - (20.0_f64 / 35.0).sqrt()),
    ];
    for ((l_mu, z_mu, l_nu, z_nu), want) in table {
        for got in [
            snso_factor(l_mu, z_mu, l_nu, z_nu),
            snso_factor(l_nu, z_nu, l_mu, z_mu),
        ] {
            assert!(
                (got - want).abs() <= 1e-15,
                "({l_mu}, {z_mu}, {l_nu}, {z_nu}): {got} vs {want}"
            );
        }
    }

    let c = molecules::light_speed().unwrap();
    let (test, _) = molecule("hbr");
    let bare = operator("hbr", c, Source::Molecular, Scaling::Bare);
    let scaled = operator("hbr", c, Source::Molecular, Scaling::Snso);
    let ao = labels(&bare, &test);
    let n = bare.uncontraction.n_uncontracted;
    // Every pair of the uncontracted set is one of the table's.
    for &(l_mu, z_mu) in &ao {
        for &(l_nu, z_nu) in &ao {
            assert!(
                table.iter().any(
                    |&((a, b, c, d), _)| (a, b, c, d) == (l_mu, z_mu, l_nu, z_nu)
                        || (a, b, c, d) == (l_nu, z_nu, l_mu, z_mu)
                ),
                "({l_mu}, {z_mu}, {l_nu}, {z_nu}) is not in the table"
            );
        }
    }
    for (k, (s, b)) in scaled.h.iter().zip(&bare.h).enumerate() {
        for j in 0..n {
            for i in 0..n {
                let f = snso_factor(ao[i].0, ao[i].1, ao[j].0, ao[j].1);
                assert_eq!(s[i + n * j], f * b[i + n * j], "h^{k} ({i}, {j})");
            }
        }
        let loose = antisymmetry(s, n);
        let contracted = scaled.contracted();
        let tight = antisymmetry(&contracted[k], scaled.uncontraction.n_contracted);
        println!("hbr SNSO h^{k}: antisymmetry {loose:.2e} uncontracted, {tight:.2e} contracted");
        assert!(
            loose <= ANTISYMMETRY_BAR && tight <= ANTISYMMETRY_BAR,
            "h^{k}"
        );
    }
}

#[test]
fn one_atom_sources_agree() {
    let c = molecules::light_speed().unwrap();
    let molecular = operator("br", c, Source::Molecular, Scaling::Snso).contracted();
    for decoupling in [Decoupling::AtomicX, Decoupling::Dlu] {
        let got = operator("br", c, Source::Atomic(decoupling), Scaling::Snso).contracted();
        let error = relative_error(&got, &molecular);
        println!("br {decoupling:?} vs molecular: {error:.2e}");
        assert!(error <= ATOM_BAR, "{decoupling:?}: {error:e}");
    }
}

/// `ζ = √(Σ_k ‖h^k‖_F² / 6)` of the 4p block, `|h^k_ij| = ζ` for a pure
/// real p triplet in any orientation.
fn zeta(h_ao: &[Vec<f64>; 3], c: &[f64], nao: usize) -> f64 {
    let h = soc::active(h_ao, c, nao);
    (h.iter().flatten().map(|x| x * x).sum::<f64>() / 6.0).sqrt()
}

/// SOC(S₀, T₁) of thioformaldehyde's CASCI(4,3) (`reference/spin_states.py`'s
/// states and orbitals), in cm⁻¹, of the contracted AO operator `h_ao`.
fn thioformaldehyde_s0_t1(h_ao: &[Vec<f64>; 3]) -> f64 {
    let stem = "spin_states/thioformaldehyde";
    let meta: Value = molecules::read_json(&format!("{stem}.json")).unwrap();
    let nao = usize::try_from(meta["nao"].as_u64().unwrap()).unwrap();
    let (mut labels, mut multiplicity, mut vectors) = (vec![], vec![], vec![]);
    for state in meta["states"].as_array().unwrap() {
        let label = state["label"].as_str().unwrap().to_owned();
        let s = usize::try_from(state["S"].as_u64().unwrap()).unwrap();
        let nelec = [0, 1].map(|k| usize::try_from(state["nelec"][k].as_u64().unwrap()).unwrap());
        let ci = molecules::read_reference(&format!("{stem}_ci_{label}")).unwrap();
        vectors.push(CiVector::new(3, nelec, ci.data).unwrap());
        multiplicity.push(2 * s + 1);
        labels.push(label);
    }
    let c = molecules::read_reference(&format!("{stem}_mo_active"))
        .unwrap()
        .data;
    let h = soc::active(h_ao, &c, nao);
    let m = soc::matrix(&h, &multiplicity, |i, j| {
        if multiplicity[i] == multiplicity[j] {
            spin_densities(&vectors[i], &vectors[j]).difference
        } else {
            spin_flip_density(&vectors[i], &vectors[j])
        }
    });
    let norms = soc::norms(&m, &multiplicity);
    let at = |l: &str| labels.iter().position(|x| x == l).unwrap();
    norms[at("singlet0") + labels.len() * at("triplet0")] * HARTREE_TO_CM
}

#[test]
fn physics_not_gated() {
    let c = molecules::light_speed().unwrap();
    for name in ["br", "thioformaldehyde"] {
        let (test, _) = molecule(name);
        let basis = test.basis(Contraction::Contracted).unwrap();
        let nao = basis.nao_sphe() as usize;
        let operators = [
            (
                "Breit–Pauli",
                breit_pauli(&basis, &point_charges(&test.molecule), c),
            ),
            (
                "X2C",
                operator(name, c, Source::Molecular, Scaling::Bare).contracted(),
            ),
            (
                "X2C + SNSO",
                operator(name, c, Source::Molecular, Scaling::Snso).contracted(),
            ),
        ];
        for (label, h) in &operators {
            if name == "br" {
                let mo = molecules::read_reference("x2c_soc/br_mo_4p").unwrap().data;
                let z = zeta(h, &mo, nao) * HARTREE_TO_CM;
                println!(
                    "br 4p {label:11}: ζ {z:9.2} cm-1, ²P splitting 3ζ/2 = {:9.2} cm-1 \
                     (experiment 3685)",
                    1.5 * z
                );
            } else {
                println!(
                    "thioformaldehyde {label:11}: SOC(S0, T1) = {:.2} cm-1",
                    thioformaldehyde_s0_t1(h)
                );
            }
        }
    }
}
