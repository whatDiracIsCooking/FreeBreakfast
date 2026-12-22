//! The parity the NEVPT2 response's tables plan `rdm3` and `rdm3_adjoint`
//! at (`docs/nevpt2.md`, "Conventions and layouts"): the streamed tables
//! the parity their caller will declare, folded over the spin-swap
//! triangle where it is even, unfolded at [`Parity::None`]; the resident
//! builders' tables, whose callers declare none, unfolded. Each holds what
//! a build at that parity takes, a tile of every determinant at CAS(4,4)
//! and the build's least, a tile of one, at L-RSB's CAS(12,12). The host
//! alone: the declarations are arithmetic over the counts.

use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len, rdm3_scratch_len};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::qd_adjoint;

/// CAS(`act`, `act`) over `aux`, `core` and `virt`, every electron
/// correlated, at the default tile cap.
fn functional(act: usize, (aux, core, virt): (usize, usize, usize)) -> Functional {
    Functional {
        counts: Counts {
            aux,
            core,
            act,
            virt,
        },
        frozen: 0,
        electrons: act,
        tile_bytes: TILE_BYTES,
    }
}

/// What the forward and a root's reverse take of the scratch over `n_det`
/// determinants of `n` orbitals declared `parity` at a tile of `width`:
/// `rdm3`'s, and `rdm3_adjoint`'s with its two outputs beside the root's
/// ȳ and (tu|vw)'s bar, as the QD adjoint lays them.
fn builds(n: usize, n_det: usize, width: usize, parity: Parity) -> (usize, usize) {
    (
        rdm3_scratch_len(n, n_det, width, parity),
        n_det + n.pow(4) + rdm3_adjoint_scratch_len(n, n_det, width, parity, true),
    )
}

/// At CAS(4,4), 36 determinants in one tile, the forward's plan rows hold
/// `rdm3` under [`Parity::None`] as the build takes it, the resident
/// builders' (once folded, 480 doubles short) and the streamed ones'; and
/// the streamed and QD tables hold the forward and the reverse at each
/// parity their caller may declare.
#[test]
fn the_forward_rows_hold_what_the_build_takes_under_no_parity() {
    let f = functional(4, (10, 2, 5));
    let n_det = 36;
    let (forward, _) = builds(4, n_det, n_det, Parity::None);
    assert!(
        f.builders_scratch(n_det).unwrap().0 >= forward,
        "the builders plan {} doubles, rdm3 unfolded takes {forward}",
        f.builders_scratch(n_det).unwrap().0
    );
    assert!(f.adjoint_scratch(n_det).unwrap().0 >= forward);
    for parity in [Parity::None, Parity::Even] {
        let (forward, reverse) = builds(4, n_det, n_det, parity);
        let streamed = f.streamed_scratch(n_det, parity).unwrap().0;
        let adjoint = rdm3_adjoint_scratch_len(4, n_det, n_det, parity, true);
        assert!(
            streamed >= forward.max(adjoint),
            "at {parity:?} the streamed builders plan {streamed} doubles, the forward takes \
             {forward} and the adjoint {adjoint}"
        );
        let (qd, _) = qd_adjoint::streamed_scratch(&f, 2, 1, (n_det, parity), (0, 0)).unwrap();
        assert!(
            qd >= forward.max(reverse),
            "at {parity:?} the QD adjoint plans {qd} doubles, the forward takes {forward} and \
             a root's reverse {reverse}"
        );
    }
}

/// At L-RSB's CAS(12,12), C24H36N+ in cc-pVDZ / cc-pVDZ-JKFIT: a caller
/// that declares [`Parity::None`] gets the unfolded plan, at least the
/// unfolded build's least, so no build outruns its declaration; the
/// resident tables, whose callers declare none, the same; and the even
/// roots' plan folds Φ, Φ̃ and their bars, under the unfolded one by more
/// than the triangle saves of `rdm3_adjoint`'s fixed regions.
#[test]
fn a_caller_that_declares_none_gets_the_unfolded_plan() {
    let f = functional(12, (2578, 87, 431));
    let n_det = 924 * 924;
    let (_, least) = builds(12, n_det, 1, Parity::None);
    let unfolded = f.streamed_scratch(n_det, Parity::None).unwrap().0;
    let folded = f.streamed_scratch(n_det, Parity::Even).unwrap().0;
    assert!(unfolded >= least - n_det - 12usize.pow(4));
    let (qd_none, _) =
        qd_adjoint::streamed_scratch(&f, 2, 2, (n_det, Parity::None), (0, 0)).unwrap();
    let (qd_even, _) =
        qd_adjoint::streamed_scratch(&f, 2, 2, (n_det, Parity::Even), (0, 0)).unwrap();
    assert!(
        qd_none >= least,
        "the QD plan {qd_none} under the unfolded least {least}"
    );
    assert!(f.adjoint_scratch(n_det).unwrap().0 >= least - n_det - 12usize.pow(4));
    assert!(qd_adjoint::adjoint_scratch(&f, n_det, (0, 0)).unwrap().0 >= least);

    let (_, even) = builds(12, n_det, 1, Parity::Even);
    let saved = least - even;
    assert!(folded >= even - n_det - 12usize.pow(4) && qd_even >= even);
    assert!(
        unfolded - folded >= saved && qd_none - qd_even >= saved,
        "folding saves {} and {} doubles of the plans, the fixed regions {saved}",
        unfolded - folded,
        qd_none - qd_even
    );
}
