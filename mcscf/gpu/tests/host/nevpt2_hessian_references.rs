//! The NEVPT2 Hessian's carried references read whole (#3342): every case
//! of `tests/data/nevpt2_hessian/` through `common::nevpt2_hessian`, its
//! geometry, active space, weights, coordinates, and each scheme's Hessian
//! with its recorded bar, against the cases' table in `tests/data/README.md`.
//! The host alone; the bytes are `tests/pytest/test_nevpt2_gradient_reference.py`'s.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host arrays: the shared helpers' and the cases' expectations"
)]

use crate::common;

use common::nevpt2_hessian::{CASES, Quantity, Scheme, read};

/// A case's atom count, CAS (electrons, orbitals), the weights' count, and
/// the Hessians it records.
type Expected = (usize, (usize, usize), usize, Vec<(Scheme, Quantity)>);

/// Per case, [`Expected`] as the README's table lists it.
fn expected(name: &str) -> Expected {
    use Quantity::{Pair, Root, Seam, State};
    use Scheme::{Casscf, Pc, Sc};
    let qd = |schemes: &[Scheme], n: usize| -> Vec<(Scheme, Quantity)> {
        schemes
            .iter()
            .flat_map(|&s| {
                let states = (0..n).map(move |k| (s, State(k)));
                let pairs = (0..n).flat_map(move |p| (p + 1..n).map(move |q| (s, Pair(p, q))));
                states.chain(pairs).collect::<Vec<_>>()
            })
            .collect()
    };
    match name {
        "h2co_skew_sto3g" | "hcn_sto3g" => (
            if name == "hcn_sto3g" { 3 } else { 4 },
            (4, 4),
            1,
            [(Casscf, Root), (Sc, Root), (Pc, Root)].to_vec(),
        ),
        "nh3_cs_sto3g" => (
            4,
            (2, 2),
            1,
            [(Casscf, Root), (Sc, Root), (Pc, Root)].to_vec(),
        ),
        "h2co_neardeg_sto3g" => (4, (4, 4), 1, [(Casscf, Root), (Pc, Root)].to_vec()),
        "h2co_skew_ccpvdz_sa3" => (4, (4, 3), 3, qd(&[Sc, Pc], 3)),
        "h2co_skew_ccpvdz_sa3_weighted" => (4, (4, 3), 3, qd(&[Pc], 3)),
        "h2co_skew_ccpvdz_sa3_w424" => (4, (4, 3), 3, qd(&[Sc], 3)),
        "h4_631g_sa2" => (4, (2, 2), 2, qd(&[Sc, Pc], 2)),
        // SC's state 1 and pair cross over and are not laddered (#1093).
        "h2nb_sto3g_sa2_hessian" => (
            4,
            (4, 3),
            2,
            [
                (Sc, State(0)),
                (Pc, State(0)),
                (Pc, State(1)),
                (Pc, Pair(0, 1)),
            ]
            .to_vec(),
        ),
        // The coupling case's system: C_01's ladders, no Hessian.
        "h2nb_sto3g_sa2" => (4, (4, 3), 2, Vec::new()),
        "nh3_c3v_631g_sa2_degenerate" => {
            (4, (8, 7), 2, [(Pc, Pair(0, 1)), (Pc, Seam(0, 1))].to_vec())
        }
        "nh3_c3v_631g" | "nh3_near_631g" | "nh3_split_631g" => {
            (4, (8, 7), 1, [(Pc, Root)].to_vec())
        }
        "ch4_td_631g" | "ch4_split_631g" => (5, (8, 8), 1, [(Pc, Root)].to_vec()),
        "hexatriene_sto3g" => (14, (6, 6), 1, [(Pc, Root)].to_vec()),
        "qd_nh3_c3v_631g_sa2" | "qd_nh3_near_631g_sa2" => (4, (8, 7), 2, [(Pc, Root)].to_vec()),
        other => panic!("no expectation for {other}"),
    }
}

#[test]
fn every_carried_case_reads_whole() {
    let on_disk: std::collections::BTreeSet<String> =
        std::fs::read_dir(common::nevpt2_hessian::path("x").parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
    let listed: std::collections::BTreeSet<String> =
        CASES.iter().map(|c| format!("{c}.json")).collect();
    assert_eq!(on_disk, listed, "CASES is the directory");

    for name in CASES {
        let case = read(name);
        let (atoms, (nelecas, ncas), roots, hessians) = expected(name);
        assert_eq!(case.name, name);
        assert_eq!(case.aux_basis, "cc-pVDZ-JKFIT", "{name}");
        assert!(!case.basis.is_empty(), "{name}");
        assert_eq!(case.atoms.len(), atoms, "{name}");
        assert!(
            case.atoms
                .iter()
                .all(|(s, r)| !s.is_empty() && r.iter().all(|x| x.is_finite())),
            "{name}"
        );
        assert_eq!((case.nelecas, case.ncas), (nelecas, ncas), "{name}");
        if let Some(active) = &case.active {
            assert_eq!(active.len(), case.ncas, "{name}");
        }
        assert_eq!(case.weights.len(), roots, "{name}");
        assert!(
            (case.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "{name}"
        );
        // The degenerate-pair ladders, PC-QD state 1 for the two `qd_`, at
        // the step's default floor.
        let first = CASES.iter().position(|c| *c == "nh3_c3v_631g").unwrap();
        let degenerate = CASES[first..].contains(&name) || name.ends_with("_degenerate");
        let state = name.starts_with("qd_").then_some(1);
        assert_eq!(case.state, state, "{name}");
        assert_eq!(case.pc_floor, degenerate.then_some(1e-10), "{name}");

        // The coordinates: k rows, orthonormal.
        let k = case.k();
        let q = &case.coordinates;
        assert_eq!(q.len(), k * k, "{name}");
        for i in 0..k {
            for j in 0..k {
                let dot: f64 = (0..k).map(|c| q[i * k + c] * q[j * k + c]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-10, "{name}: q_{i} · q_{j} = {dot}");
            }
        }
        assert!(case.irreps.is_empty() || case.irreps.len() == k, "{name}");

        // Each scheme's Hessians, finite, symmetric within their bars, the
        // bars positive.
        let found: Vec<_> = case
            .hessians
            .iter()
            .map(|h| (h.scheme, h.quantity))
            .collect();
        assert_eq!(found, hessians, "{name}");
        for h in &case.hessians {
            let k = h.block.len();
            assert!(h.block.iter().all(|&c| c < case.k()), "{name}");
            assert_eq!(h.hessian.len(), k * k, "{name}");
            assert_eq!(h.bar.len(), k * k, "{name}");
            assert!(h.hessian.iter().all(|v| v.is_finite()), "{name}");
            assert!(
                h.bar.iter().all(|b| b.is_finite() && *b > 0.0 && *b < 1e-5),
                "{name}: {:?} {:?} bar",
                h.scheme,
                h.quantity
            );
            assert!(h.hessian.iter().any(|v| v.abs() > 1e-3), "{name}");
            for i in 0..k {
                for j in 0..i {
                    let gap = (h.hessian[i * k + j] - h.hessian[j * k + i]).abs();
                    assert!(gap <= h.bar[i * k + j], "{name}: H[{i}][{j}] asymmetric");
                }
            }
            assert_eq!(
                h.w.is_some(),
                matches!(h.quantity, Quantity::Seam(..)),
                "{name}"
            );
        }
    }
}

/// The one case with symmetry-adapted coordinates and a failed block:
/// `nh3_cs_sto3g`'s SC is held on its A′ block alone, the three failing
/// pairs in A″ × A″.
#[test]
fn nh3_cs_records_its_irreps_and_scs_failed_block() {
    let case = read("nh3_cs_sto3g");
    assert_eq!(case.irreps.iter().filter(|i| *i == "A'").count(), 7);
    assert_eq!(case.irreps.iter().filter(|i| *i == "A''").count(), 5);
    assert_eq!(case.symmetric_block_only, [Scheme::Sc]);
    assert_eq!(case.active.as_deref(), Some(&[3, 5][..]));
    let sc = case.hessian(Scheme::Sc, Quantity::Root).unwrap();
    assert_eq!(sc.failing_pairs, [(7, 8), (8, 10), (8, 11)]);
    for &(i, j) in &sc.failing_pairs {
        assert_eq!(
            (case.irreps[i].as_str(), case.irreps[j].as_str()),
            ("A''", "A''")
        );
    }
    let pc = case.hessian(Scheme::Pc, Quantity::Root).unwrap();
    assert!(pc.failing_pairs.is_empty());
}
