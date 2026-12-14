//! The NEVPT2 response's RDM tiles, declared under a cap (#3941,
//! `docs/nevpt2_gradient.md`, "What it holds"): the scratch the builders,
//! their adjoint and the QD adjoint declare holds the `n_act⁶` arrays
//! whole and the tile of determinants that forms them at most 512 MiB,
//! never under one determinant's. The host alone: the declarations are
//! arithmetic over the counts.

use fb_ci::rdm::{rdm3_adjoint_scratch_len, rdm3_scratch_len};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::qd_adjoint;

/// The cap's doubles.
const CAP: usize = (512 << 20) / size_of::<f64>();

/// L-RSB, C24H36N+, cc-pVDZ (530 orbitals) / cc-pVDZ-JKFIT (2578 aux), at
/// CAS(`act`, `act`), every electron correlated: the case whose
/// declarations grew as `n_act⁴ n_det`, to 551 GiB at CAS(12,12).
fn lrsb(act: usize) -> Functional {
    let core = 93 - act / 2;
    Functional {
        counts: Counts {
            aux: 2578,
            core,
            act,
            virt: 530 - core - act,
        },
        frozen: 0,
        electrons: act,
    }
}

/// C(n, k), the strings of k electrons in n orbitals.
fn choose(n: usize, k: usize) -> usize {
    (0..k).fold(1, |c, i| c * (n - i) / (i + 1))
}

/// At CAS(12,12), 924² determinants, each declaration past its tile of
/// one determinant is under the cap (twice it for the QD adjoint, which
/// holds the hand-off's tile and a root's own at once), beside the CI
/// vectors it holds; at CAS(4,4), 36 determinants, the tile is every
/// determinant's.
#[test]
fn the_tiles_are_capped_and_a_small_vector_is_one_tile() {
    let f = lrsb(12);
    let n_det = choose(12, 6).pow(2);
    let (builders, one) = (
        f.builders_scratch(n_det).unwrap(),
        f.builders_scratch(1).unwrap(),
    );
    assert!(builders.0 - one.0 <= CAP, "the builders' tile past the cap");
    let (adjoint, one) = (
        f.adjoint_scratch(n_det).unwrap(),
        f.adjoint_scratch(1).unwrap(),
    );
    assert!(adjoint.0 - one.0 <= CAP, "the adjoint's tile past the cap");
    let qd = qd_adjoint::adjoint_scratch(&f, n_det, (0, 0)).unwrap();
    let one = qd_adjoint::adjoint_scratch(&f, 1, (0, 0)).unwrap();
    assert!(
        qd.0 - one.0 <= 2 * CAP + 3 * n_det,
        "the QD adjoint's tiles past the cap: {} doubles over one determinant's",
        qd.0 - one.0
    );

    // Counts small enough that the tile is the largest tenant.
    let f = Functional {
        counts: Counts {
            aux: 10,
            core: 2,
            act: 4,
            virt: 5,
        },
        frozen: 0,
        electrons: 4,
    };
    let n_det = choose(4, 2).pow(2);
    assert!(f.builders_scratch(n_det).unwrap().0 >= rdm3_scratch_len(4, n_det));
    assert!(f.adjoint_scratch(n_det).unwrap().0 >= rdm3_adjoint_scratch_len(4, n_det, true));
}
