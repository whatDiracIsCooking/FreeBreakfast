//! The NEVPT2 response's RDM tiles and aux batches, declared under a cap
//! (`docs/nevpt2_gradient.md`, "What it holds"): the scratch
//! the builders, their adjoint and the QD adjoint declare holds the
//! `n_act⁶` arrays whole and the tile of determinants that forms them at
//! most 256 MiB, never under one determinant's, and the `n_aux n_mo²`
//! batches of Λ's copy, Λ's read-back and z^c's products at most 256 MiB
//! each, never under one row's; the builders' tangent's `rdm3` tile the
//! same. Beside the tile, `rdm3`'s Φ and Φ̃ over the spin-swap triangle
//! where the roots are even, at `N_α = N_β`, and over every determinant for
//! the tangent's vectors, which declare no parity. The host alone: the
//! declarations are arithmetic over the counts.

use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len, rdm3_scratch_len};
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core_gpu::budget::Layout;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::{qd_adjoint, zc};

/// The cap's doubles.
const CAP: usize = (256 << 20) / size_of::<f64>();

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

/// The doubles `rdm3`'s fixed regions, Φ and Φ̃, hold at `n_det`
/// determinants of `n` orbitals of a vector declared `parity` past one
/// determinant's: not a tile, so outside the cap.
fn phi(n: usize, n_det: usize, parity: Parity) -> usize {
    rdm3_scratch_len(n, n_det, 0, parity) - rdm3_scratch_len(n, 1, 0, Parity::None)
}

/// The doubles `rdm3_adjoint`'s fixed regions with the f3 bars, Φ, Φ̃ and
/// their bars, hold at `n_det` determinants of `n` orbitals unfolded past
/// one determinant's: not a tile, so outside the cap.
fn adjoint_phi(n: usize, n_det: usize) -> usize {
    rdm3_adjoint_scratch_len(n, n_det, 0, Parity::None, true)
        - rdm3_adjoint_scratch_len(n, 1, 0, Parity::None, true)
}

/// C(n, k), the strings of k electrons in n orbitals.
fn choose(n: usize, k: usize) -> usize {
    (0..k).fold(1, |c, i| c * (n - i) / (i + 1))
}

/// At CAS(12,12), 924² determinants, each declaration past its tile of
/// one determinant is under the cap (twice it for the QD adjoint, which
/// holds the hand-off's tile and a root's own at once), beside the CI
/// vectors it holds and `rdm3`'s Φ and Φ̃, over the triangle's 924 · 925 / 2
/// rows of the even roots, or the adjoint's Φ, Φ̃ and their bars, over
/// every determinant, as a caller may declare no parity; at CAS(4,4), 36
/// determinants, the tile is every determinant's.
#[test]
fn the_tiles_are_capped_and_a_small_vector_is_one_tile() {
    let f = lrsb(12);
    let n_det = choose(12, 6).pow(2);
    assert_eq!(f.parity(n_det), Parity::Even);
    let (builders, one) = (
        f.builders_scratch(n_det).unwrap(),
        f.builders_scratch(1).unwrap(),
    );
    let held = phi(12, n_det, Parity::Even);
    assert!(
        builders.0 - one.0 <= CAP + held,
        "the builders' tile past the cap"
    );
    let held = held.max(adjoint_phi(12, n_det));
    let (adjoint, one) = (
        f.adjoint_scratch(n_det).unwrap(),
        f.adjoint_scratch(1).unwrap(),
    );
    assert!(
        adjoint.0 - one.0 <= CAP + held,
        "the adjoint's tile past the cap"
    );
    let qd = qd_adjoint::adjoint_scratch(&f, n_det, (0, 0)).unwrap();
    let one = qd_adjoint::adjoint_scratch(&f, 1, (0, 0)).unwrap();
    assert!(
        qd.0 - one.0 <= 2 * CAP + 3 * n_det + held,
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
    assert!(
        f.builders_scratch(n_det).unwrap().0 >= rdm3_scratch_len(4, n_det, n_det, Parity::Even)
    );
    assert!(
        f.adjoint_scratch(n_det).unwrap().0
            >= rdm3_adjoint_scratch_len(4, n_det, n_det, Parity::None, true)
    );
}

/// At L-RSB's CAS(12,12), every `n_aux n_mo²` tenant the adjoint, the
/// orbital source and z^c declare is a batch under the cap, never the
/// whole 5.4 GiB: Λ's copy for its symmetrization, Λ's columns on
/// their way down beside D, and z^c's two products beside its held arrays
/// and the sigma's phases; at counts whose tensors fit the cap, one batch,
/// the whole tensor's.
#[test]
fn the_aux_batches_are_capped_and_a_small_case_is_one_batch() {
    let f = lrsb(12);
    let (n, m, q, a) = (530, f.n_mo(), f.counts.aux, f.counts.act);
    let whole = q * m * m;
    let (adjoint, _) = f.adjoint_scratch(1).unwrap();
    assert!(
        adjoint <= CAP.max(f.builders_scratch(1).unwrap().0),
        "the adjoint's Λ copy past the cap: {adjoint} doubles, Λ {whole}"
    );
    let (d, pinned) = f.source_scratch(n);
    assert_eq!(d, n * m);
    assert!(
        pinned - n * m <= CAP,
        "Λ's read-back past the cap: {pinned} doubles"
    );
    let set = StringSet::new(a, a / 2).unwrap();
    let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
    let n_det = sigma.dim(CiLayout::Full);
    let phases = n_det + sigma.scratch_len(CiLayout::Full);
    let held = 2 * m * m + 2 * q + a * a + 1;
    let (zc, _, _) = zc::adjoint_batched_scratch(&f, 1, &sigma);
    assert!(
        zc - held <= CAP.max(phases),
        "z^c's products past the cap: {zc} doubles"
    );

    let f = Functional {
        counts: Counts {
            aux: 10,
            core: 2,
            act: 4,
            virt: 5,
        },
        frozen: 1,
        electrons: 4,
    };
    let m = f.n_mo();
    assert!(f.adjoint_scratch(36).unwrap().0 >= 10 * m * m);
    assert_eq!(f.source_scratch(14).1, 10 * m * m + 14 * m);
    let set = StringSet::new(4, 2).unwrap();
    let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
    assert_eq!(
        zc::adjoint_batched_scratch(&f, 3, &sigma),
        zc::adjoint_scratch(&f, 3, &sigma)
    );
}

/// At L-RSB's CAS(12,12), the builders' tangent (the NEVPT2 Hessian's t_x
/// run) declares its `rdm3` tile under the cap, as the builders do, not
/// at every one of the 924² determinants: past its tile of one
/// determinant only the cap, the moved vector and `rdm3`'s Φ and Φ̃, and
/// the whole
/// declaration (B_vv and its tangent most of it) under the uncapped tile
/// alone; at CAS(4,4), 36 determinants, one tile, every
/// determinant's.
#[test]
fn the_tangents_rdm3_tile_is_capped_and_a_small_vector_is_one_tile() {
    let f = lrsb(12);
    let n_det = choose(12, 6).pow(2);
    let (tangent, one) = (
        f.tangent_scratch(n_det).unwrap().0,
        f.tangent_scratch(1).unwrap().0,
    );
    assert!(
        tangent - one <= CAP + n_det + phi(12, n_det, Parity::None),
        "the tangent's tile past the cap: {} doubles over one determinant's",
        tangent - one
    );
    let uncapped = rdm3_scratch_len(12, n_det, n_det, Parity::None);
    assert!(
        tangent < uncapped,
        "the tangent declares {tangent} doubles, the uncapped tile {uncapped}"
    );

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
    assert!(f.tangent_scratch(n_det).unwrap().0 >= rdm3_scratch_len(4, n_det, n_det, Parity::None));
}
