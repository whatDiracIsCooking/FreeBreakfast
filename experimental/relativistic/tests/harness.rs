//! The reference harness end to end (#5447, #5635, #6161): S, T and V of every
//! case of `molecules.json`, each set's molecules (`names_in`) in it
//! contracted and uncontracted, from `fb-integrals-host` against PySCF's
//! `int1e_ovlp`, `int1e_kin` and `int1e_nuc` carried to the tree by
//! `reference/common.py` (`reference/molecules.py` writes them). Agreement
//! proves the AO order and normalization map every later module's
//! reference goes through: cc-pVDZ's eight molecules (#5447), HBr, HI
//! and I in x2c-SVPall (#5635), whose I s exponents reach 2.0e6, and with
//! TlH, AuH, Tl and Au there and in x2c-SVPall-2c (#6161), whose f shells
//! are the first here. The two x2c sets' fitting sets are held the same way
//! by their metric `(P|Q)` against `int2c2e`, to what
//! `fb_stamps::accd` generates, and to a metric that factors.
//!
//! The bar is 1e-10 of each matrix's largest element: the rounding of the
//! Hermite recursions at the sets' tightest exponents, times the
//! contraction norms.

use fb_basis::{BasisSet, BasisStamp};
use fb_host_scf::{linalg::cholesky, three_center};
use fb_integrals_host::df_metric::metric;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::{pvp, pvp_gradient, pvp_hessian};
use fb_stamps::accd::{contracted_shells, coulomb_distance};
use serde_json::{Value, json};

const BAR: f64 = 1e-10;

/// The sets with a generated fitting set.
const HEAVY_SETS: [BasisName; 2] = [BasisName::X2cSvpAll, BasisName::X2cSvpAll2c];

/// The molecules whose `(P|Q)` is committed, `molecules.py`'s `AUX_CASES`.
const AUX_MOLECULES: [&str; 4] = ["hbr", "hi", "tlh", "auh"];

/// The fitting sets' settings (#6161): the primitive candidates' and the
/// contraction's thresholds.
const CANDIDATE_THRESHOLD: f64 = 1e-6;
const CONTRACTION_THRESHOLD: f64 = 1e-4;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

#[test]
fn one_electron_matrices_match_pyscf() {
    for set in BasisName::ALL {
        let mut worst = (0.0_f64, String::new());
        for name in molecules::names_in(set).unwrap() {
            let test = molecules::load(&name).unwrap();
            for contraction in Contraction::ALL {
                let basis = test.basis_in(set, contraction).unwrap();
                let n = basis.nao_sphe() as usize;
                let charges = point_charges(&test.molecule);
                for (label, packed) in [
                    ("s", overlap(&basis)),
                    ("t", kinetic(&basis)),
                    ("v", potential_en(&basis, &charges)),
                ] {
                    let file = format!("harness/{}_{label}", test.case(set, contraction));
                    let want = molecules::read_reference(&file).unwrap();
                    assert_eq!(want.shape, [n, n], "{file}");
                    let error = relative_error(&unpack_lower(n, &packed), &want.data);
                    println!("{file:48} n {n:3}  {error:.2e}");
                    assert!(error <= BAR, "{file}: {error:e} of the largest element");
                    if error > worst.0 {
                        worst = (error, file);
                    }
                }
            }
        }
        println!("{}: largest {:.2e} ({})", set.label(), worst.0, worst.1);
    }
}

#[test]
fn basis_in_cc_pvdz_is_basis() {
    let test = molecules::load("hbr").unwrap();
    for contraction in Contraction::ALL {
        let a = test.basis(contraction).unwrap();
        let b = test.basis_in(BasisName::CcPvdz, contraction).unwrap();
        assert_eq!(a.nao_sphe(), b.nao_sphe());
        assert_eq!(overlap(&a), overlap(&b));
        assert_eq!(
            test.case(BasisName::CcPvdz, contraction),
            format!("hbr_{}", contraction.label())
        );
    }
    assert_eq!(
        test.case(BasisName::X2cSvpAll, Contraction::Uncontracted),
        "hbr_x2c-svpall_uncontracted"
    );
    assert_eq!(
        test.case(BasisName::X2cSvpAll2c, Contraction::Contracted),
        "hbr_x2c-svpall-2c_contracted"
    );
    assert_eq!(
        test.aux_case(BasisName::X2cSvpAll2c),
        "hbr_x2c-svpall-2c_aux"
    );
    // cc-pVDZ stops at Kr: I is placed in the x2c sets only.
    assert!(
        molecules::load("hi")
            .unwrap()
            .basis(Contraction::Contracted)
            .is_err()
    );
}

/// The highest l of `basis`.
fn l_max(basis: &BasisSet) -> usize {
    basis
        .shells()
        .iter()
        .map(|s| s.angular_momentum() as usize)
        .max()
        .unwrap()
}

/// `(P|Q)` of each x2c set's fitting set against PySCF's `int2c2e`, whose
/// lower triangle is committed in `metric`'s packing. The s functions of
/// two different atoms are held to the closed form in extended precision
/// instead: libcint's s–s primitives are good to 7e-14 relative and the
/// acCD contractions cancel by up to 1e5, so `int2c2e` itself is up to
/// 6e-10 off there (`molecules.py`'s `fitting_metric`).
#[test]
fn fitting_metrics_match_pyscf() {
    for set in HEAVY_SETS {
        for name in AUX_MOLECULES {
            let test = molecules::load(name).unwrap();
            let aux = test.aux_in(set).unwrap();
            let file = format!("harness/{}_pq", test.aux_case(set));
            let want = molecules::read_reference(&file).unwrap();
            let got = metric(&aux);
            assert_eq!(want.data.len(), got.len(), "{file}");
            let error = relative_error(&got, &want.data);
            println!("{file:36} naux {:3}  {error:.2e}", aux.nao_sphe());
            assert!(error <= BAR, "{file}: {error:e} of the largest element");
        }
    }
}

/// Every molecule's fitting metric in every set, factored as
/// `fb_host_scf::jk::Fit::new` factors it.
#[test]
fn fitting_metrics_have_a_cholesky_factor() {
    for set in BasisName::ALL {
        for name in molecules::names_in(set).unwrap() {
            let aux = molecules::load(&name).unwrap().aux_in(set).unwrap();
            let n = aux.nao_sphe() as usize;
            let l = cholesky(&unpack_lower(n, &metric(&aux)), n)
                .unwrap_or_else(|e| panic!("{} {name}: {e}", set.label()));
            let pivots = (0..n).map(|i| l[i + n * i] * l[i + n * i]);
            let (low, high) =
                pivots.fold((f64::INFINITY, 0.0_f64), |(a, b), p| (a.min(p), b.max(p)));
            println!(
                "{:13} {name:16} naux {n:3}  pivots {low:.2e} to {high:.2e}",
                set.label()
            );
        }
    }
}

/// The two x2c sets reach f (Au, Tl) and their fitting sets i: within what
/// the `p·Vp` integrals and their derivatives, and `fb_host_scf`'s
/// three-centre integrals, take, so every later module may place every
/// element of either set.
#[test]
fn the_x2c_sets_are_within_every_momentum_limit() {
    for set in HEAVY_SETS {
        for (name, orbital, fitting) in [("br", 2, 4), ("i", 2, 4), ("tlh", 3, 6), ("auh", 3, 6)] {
            let test = molecules::load(name).unwrap();
            for contraction in Contraction::ALL {
                let l = l_max(&test.basis_in(set, contraction).unwrap());
                assert_eq!(l, orbital, "{name} in {}", set.label());
                for (limit, what) in [
                    (pvp::MAX_MOMENTUM, "pvp"),
                    (pvp_gradient::MAX_MOMENTUM, "pvp_gradient"),
                    (pvp_hessian::MAX_MOMENTUM, "pvp_hessian"),
                    (three_center::MAX_MOMENTUM, "host_scf's three_center"),
                ] {
                    assert!(l <= limit, "{name}: l {l} is past {what}'s {limit}");
                }
            }
            let l = l_max(&test.aux_in(set).unwrap());
            assert_eq!(l, fitting, "{name} in {}'s fitting set", set.label());
            assert!(l <= three_center::AUX_MAX_MOMENTUM);
        }
    }
}

/// Element `z`'s fitting shells, from its contracted orbital ones.
fn fitting_shells(orbital: &BasisStamp, z: i32) -> Vec<fb_basis::ShellStamp> {
    contracted_shells(
        z,
        orbital.shells_for(z).unwrap(),
        CANDIDATE_THRESHOLD,
        CONTRACTION_THRESHOLD,
        None,
        None,
    )
}

/// The committed fitting sets are what `fb_stamps::accd` generates from the
/// committed orbital sets, function for function within 1e-8 in the Coulomb
/// norm, the bar `fb-stamps` holds its own committed sets to.
#[test]
fn fitting_sets_are_the_generated_ones() {
    for set in HEAVY_SETS {
        let (orbital, committed) = (set.stamp().unwrap(), set.aux_stamp().unwrap());
        assert!(
            committed
                .element_shells()
                .keys()
                .eq(orbital.element_shells().keys())
        );
        for (&z, theirs) in committed.element_shells() {
            let mine = fitting_shells(&orbital, z);
            assert_eq!(mine.len(), theirs.len(), "{} Z={z}", set.label());
            let functions: u32 = mine.iter().map(|s| s.function_count_sphe()).sum();
            let worst = mine
                .iter()
                .zip(theirs)
                .fold(0.0_f64, |m, (a, b)| m.max(coulomb_distance(a, b)));
            println!(
                "{:13} Z {z:2}  {functions:3} functions  {worst:.1e}",
                set.label()
            );
            assert!(worst <= 1e-8, "{} Z={z}: {worst:e}", set.label());
        }
    }
}

/// `shells` as BSE `electron_shells`: one general contraction per l, each
/// number its shortest round-trip decimal (`tools/stamps`'
/// `free-breakfast-accd` writes the carried sets so).
fn bse_shells(shells: &[fb_basis::ShellStamp]) -> Vec<Value> {
    shells
        .chunk_by(|a, b| a.angular_momentum() == b.angular_momentum())
        .map(|columns| {
            let l = columns[0].angular_momentum();
            let decimals = |f: fn(&fb_basis::Primitive) -> f64, s: &fb_basis::ShellStamp| {
                s.primitives()
                    .iter()
                    .map(|p| format!("{:?}", f(p)))
                    .collect::<Vec<_>>()
            };
            let coefficients: Vec<_> = columns
                .iter()
                .map(|s| decimals(|p| p.coefficient, s))
                .collect();
            json!({
                "function_type": if l <= 1 { "gto" } else { "gto_spherical" },
                "region": "",
                "angular_momentum": [l],
                "exponents": decimals(|p| p.exponent, &columns[0]),
                "coefficients": coefficients,
            })
        })
        .collect()
}

/// Writes `reference/data/basis/<set>-acCD.json`, the x2c sets' fitting
/// sets, which the tests above and `reference/common.py` read. Run by hand
/// after a change of either orbital document, before
/// `reference/molecules.py`.
#[test]
#[ignore = "writes the committed fitting sets"]
fn write_fitting_sets() {
    for set in HEAVY_SETS {
        let orbital = set.stamp().unwrap();
        let elements: serde_json::Map<String, Value> = orbital
            .element_shells()
            .keys()
            .map(|&z| {
                let shells = bse_shells(&fitting_shells(&orbital, z));
                (z.to_string(), json!({ "electron_shells": shells }))
            })
            .collect();
        let name = format!("{}-acCD", set.label());
        let document = json!({
            "molssi_bse_schema": { "schema_type": "complete", "schema_version": "0.1" },
            "name": name,
            "names": [name],
            "family": "accd",
            "role": "jkfit",
            "function_types": ["gto", "gto_spherical"],
            "description": format!(
                "acCD fitting set of {}, fb_stamps::accd::contracted_shells at \
                 {CANDIDATE_THRESHOLD:e} and {CONTRACTION_THRESHOLD:e}, written by \
                 experimental/relativistic/tests/harness.rs (S. Lehtola, \
                 arXiv:2106.11081 and arXiv:2306.11039)",
                set.label()
            ),
            "elements": elements,
        });
        let path = molecules::reference_dir()
            .join("basis")
            .join(format!("{name}.json"));
        let text = serde_json::to_string_pretty(&document).unwrap();
        std::fs::write(&path, text + "\n").unwrap();
        println!("wrote {}", path.display());
    }
}

#[test]
fn constants_carry_pyscf_light_speed() {
    let c = molecules::light_speed().unwrap();
    assert!((c - 137.036).abs() < 1e-3, "c = {c}");
}

#[test]
fn the_table_is_the_milestone_set() {
    let names = molecules::names().unwrap();
    let expected = [
        "water",
        "h2s",
        "hbr",
        "formaldehyde",
        "thioformaldehyde",
        "o",
        "s",
        "br",
        "hi",
        "i",
        "tlh",
        "auh",
        "tl",
        "au",
    ];
    assert_eq!(names, expected);
    assert_eq!(
        molecules::names_in(BasisName::CcPvdz).unwrap(),
        expected[..8]
    );
    assert_eq!(
        molecules::names_in(BasisName::X2cSvpAll).unwrap(),
        ["hbr", "hi", "i", "tlh", "auh", "tl", "au"]
    );
    assert_eq!(
        molecules::names_in(BasisName::X2cSvpAll2c).unwrap(),
        ["hbr", "hi", "br", "i", "tlh", "auh", "tl", "au"]
    );
    for (atom, multiplicity) in [("br", 2), ("i", 2), ("tl", 2), ("au", 2)] {
        let atom = molecules::load(atom).unwrap();
        assert_eq!(
            (atom.molecule.natoms(), atom.molecule.multiplicity()),
            (1, multiplicity)
        );
    }
    for hydride in ["hi", "tlh", "auh"] {
        let hydride = molecules::load(hydride).unwrap();
        assert_eq!(
            (hydride.molecule.natoms(), hydride.molecule.multiplicity()),
            (2, 1)
        );
    }
}
