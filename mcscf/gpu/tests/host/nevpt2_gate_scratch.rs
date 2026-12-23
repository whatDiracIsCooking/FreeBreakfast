//! The NEVPT2 Lagrangian's gate takes its Fock builds' active-space
//! integrals and `fock::build`'s scratch from the front of the one scratch,
//! a fifth user of it beside the adjoint, the walk, the orbital source and
//! z^c (`docs/nevpt2_gradient.md`, "What it holds"). Where the others
//! cover it, as at L-RSB, the layout is the old one less those spans; where
//! it is the largest, the one scratch grows to it and no further. The host
//! alone: the layout is arithmetic over the counts.

use fb_ci::rdm::Parity;
use fb_ci::strings::StringSet;
use fb_core_gpu::budget::Layout;
use fb_integrals::df_eri::EriDims;
use fb_mcscf::fock;
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::Spans;

/// Dimensions of `n_ao` orbitals and `n_aux` aux functions, nothing else
/// counted: all the layout reads.
fn dims(n_ao: usize, n_aux: usize) -> EriDims {
    EriDims {
        n_ao,
        n_shell: 0,
        n_prim: 0,
        n_shell_pair: 0,
        n_col: 0,
        classes: Vec::new(),
        n_aux,
        n_aux_shell: 0,
        n_aux_prim: 0,
        aux_shells_of_l: Vec::new(),
    }
}

/// CAS(`act`, `act`) over `n_ao` orbitals, `core` of them doubly occupied,
/// every electron correlated, at the default tile cap.
fn functional(n_ao: usize, aux: usize, core: usize, act: usize) -> Functional {
    Functional {
        counts: Counts {
            aux,
            core,
            act,
            virt: n_ao - core - act,
        },
        frozen: 0,
        electrons: act,
        tile_bytes: TILE_BYTES,
    }
}

/// The doubles one gate's Fock build takes of the one scratch: h_eff,
/// (tu|vw), ppaa and papa at the moved C, and `fock::build`'s scratch.
fn fock_at(n_ao: usize, act: usize) -> usize {
    let a2 = act * act;
    a2 + a2 * a2 + 2 * n_ao * n_ao * a2 + fock::scratch_len(n_ao, n_ao, act)
}

/// The streamed layout's device bytes and its scratch users by name, the
/// last five of [`Spans::parts`].
fn lay(
    f: &Functional,
    dims: &EriDims,
    (roots, seeds, gate): (usize, usize, bool),
    walk: (usize, usize),
) -> (usize, [(&'static str, usize); 5]) {
    let set = StringSet::new(f.counts.act, f.electrons / 2).unwrap();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let spans = Spans::streamed(
        &mut device,
        &mut pinned,
        f,
        ((&set, &set), Parity::Even),
        (dims, roots),
        walk,
        (seeds, gate),
        false,
    )
    .unwrap();
    let parts = spans.parts();
    let users = [parts[3], parts[4], parts[5], parts[6], parts[7]];
    (device.bytes(), users)
}

/// L-RSB, C24H36N+, cc-pVDZ (530 orbitals) / cc-pVDZ-JKFIT (2578 aux), at
/// CAS(12,12), its gradient and coupling's QD layout over two roots and two
/// seeds: the gate's 0.614 GiB lies under the adjoint's share, so the
/// one scratch is the other four's and the layout drops by all of it.
#[test]
fn at_lrsb_the_gates_fock_builds_lie_in_the_one_scratch() {
    let (n, q, act) = (530, 2578, 12);
    let f = functional(n, q, 93 - act / 2, act);
    let (_, users) = lay(&f, &dims(n, q), (2, 2, true), (1 << 27, 1 << 27));
    assert_eq!(users[4], ("the gate's", fock_at(n, act)));
    let others = users[..4].iter().map(|u| u.1).fold(0, usize::max);
    assert!(
        users[4].1 < others,
        "the gate's {} doubles are past the other users' {others}: the one scratch would grow",
        users[4].1
    );
}

/// CAS(4,4) over 24 orbitals and 116 aux functions, one root: with the
/// gate on its Fock builds are the one scratch's fifth user, with it off
/// none, and the gate's layout is past the ungated one by at least what
/// the gate's builds take beyond the other users.
#[test]
fn a_small_layout_holds_the_gates_fock_builds_and_without_the_gate_none() {
    let (n, q, act) = (24, 116, 4);
    let (f, dims) = (functional(n, q, 3, act), dims(n, q));
    let (on, users) = lay(&f, &dims, (1, 1, true), (64, 64));
    let (off, without) = lay(&f, &dims, (1, 1, false), (64, 64));
    assert_eq!(users[4], ("the gate's", fock_at(n, act)));
    assert_eq!(without[4], ("the gate's", 0));
    let others = users[..4].iter().map(|u| u.1).fold(0, usize::max);
    let grown = users[4].1.saturating_sub(others) * size_of::<f64>();
    assert!(
        on >= off + grown,
        "the gated layout is {on} bytes, under the ungated {off} and the gate's {grown} past the one scratch"
    );
}
