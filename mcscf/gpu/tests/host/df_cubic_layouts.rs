//! A state average's cubic steps lay their bodies' spans one past the
//! other in one lease, since a lease hands its bytes out once
//! (`docs/memory.md`, "Step scratch"): `df_cubic` [`K3Spans::averaged`]
//! and [`K3AverageSpans`], `casscf_cubic_response` z^x's [`cp_layout`]
//! and [`ResponseSpans::averaged`], and `casscf_cubic_roots` a root's
//! [`BodySpans::new`], [`K3Spans::new`] and [`ResponseSpans::averaged`],
//! then its path's [`cp_layout`].
//! The host alone: a heap-backed ledger,
//! carved and never launched on.

use fb_basis::BasisStamp;
use fb_ci::strings::StringSet;
use fb_core_gpu::budget::{Backing, Cap, Caps, Kind, Layout, Ledger};
use fb_integrals::df_eri::EriDims;
use fb_mcscf::df_cubic::{K3AverageSpans, K3Spans, ResponseSpans};
use fb_mcscf::df_hessian::{BodySpans, CpRun, cp_layout};

/// Water in 6-31G over cc-pVDZ-JKFIT, CAS(4,4) over three core orbitals,
/// root 1 of an average at unequal weights.
struct Case {
    dims: EriDims,
    atoms: usize,
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    weights: [f64; 2],
    root: usize,
}

fn case() -> Case {
    let xyz = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
    let molecule = fb_io::xyz::parse_xyz(xyz, 0, 1).unwrap();
    let place = |stamp: BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    Case {
        orbitals: (dims.n_ao, 3, 4),
        dims,
        atoms: molecule.natoms() as usize,
        sets: (StringSet::new(4, 2).unwrap(), StringSet::new(4, 2).unwrap()),
        weights: [0.6, 0.4],
        root: 1,
    }
}

/// A heap-backed ledger whose one step declares `bytes`, `(device,
/// pinned)` on gpu0.
fn ledger(bytes: (usize, usize)) -> Ledger {
    let cap = Cap {
        written: Some(1 << 32),
        used: 1 << 32,
        reading: None,
    };
    let caps = Caps {
        device: Vec::from([cap]),
        host: cap,
    };
    let ledger = Ledger::new(caps, Backing::Host, Vec::from([0]), false);
    let budget = ledger.budget("step");
    budget.scratch(0, Kind::Device, bytes.0);
    budget.scratch(0, Kind::Pinned, bytes.1);
    ledger.finish(&["step"], &[Vec::new()]).unwrap();
    ledger
}

/// `df_cubic`'s two bodies at the root: [`K3AverageSpans`] past
/// [`K3Spans::averaged`] in the same layouts, which then hold both.
#[test]
fn k3_average_lays_past_the_averaged_k3() {
    let s = case();
    let at = (&s.dims, s.atoms);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let k3 = K3Spans::averaged((&mut device, &mut pinned), at, s.orbitals, &s.sets, s.atoms)
        .unwrap()
        .bytes();
    let former = K3AverageSpans::new(
        (&mut device, &mut pinned),
        at,
        s.orbitals,
        &s.sets,
        &s.weights,
        s.atoms,
    )
    .unwrap()
    .bytes();
    let alone = K3AverageSpans::new(
        (&mut Layout::new(), &mut Layout::new()),
        at,
        s.orbitals,
        &s.sets,
        &s.weights,
        s.atoms,
    )
    .unwrap()
    .bytes();
    assert_eq!(former, (device.bytes(), pinned.bytes()));
    assert!(
        former.0 >= k3.0 + alone.0 && former.1 >= k3.1 + alone.1,
        "the former's {alone:?} bytes lie past k3's {k3:?}, to {former:?}"
    );
}

/// `casscf_cubic_response`'s two bodies at the root:
/// [`ResponseSpans::averaged`] past z^x's [`cp_layout`], carved from one
/// lease after a stand-in for every CP tenant.
#[test]
fn the_averaged_response_lays_past_the_cp_layout() {
    let s = case();
    let mut cp = cp_layout(
        (&mut Layout::new(), &mut Layout::new()),
        &s.dims,
        s.orbitals,
        &s.sets,
        (&s.weights, false, CpRun::Terms),
        (1, (s.atoms, s.atoms), s.atoms),
    )
    .unwrap();
    let held = (cp.device.bytes(), cp.pinned.bytes());
    let spans = ResponseSpans::averaged(
        (&mut cp.device, &mut cp.pinned),
        (&s.dims, s.atoms),
        s.orbitals,
        &s.sets,
        (&s.weights, s.root),
        s.atoms,
    )
    .unwrap();
    assert_eq!(spans.bytes(), (cp.device.bytes(), cp.pinned.bytes()));
    let books = ledger(spans.bytes());
    let lease = books.lease("step");
    let _cp_device = lease.device(0, Layout::new().span::<u8>(held.0));
    let _cp_pinned = lease.pinned(0, Layout::new().span::<u8>(held.1));
    assert!(
        spans.others().0 >= held.0 && spans.others().1 >= held.1,
        "the manager's passes start past the CP tenants' {held:?} bytes, at {:?}",
        spans.others()
    );
    let _tenants = spans.carve(&lease);
}

/// `casscf_cubic_roots`' three bodies at a root: [`BodySpans::new`], the
/// state-specific [`K3Spans::new`] and [`ResponseSpans::averaged`], each
/// past the one before in the same layouts, carved from one lease after a
/// stand-in for the two that have no public carve.
#[test]
fn a_roots_body_k3_and_response_lay_past_one_another() {
    let s = case();
    let at = (&s.dims, s.atoms);
    let space = (s.orbitals.1, s.orbitals.2);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let body = BodySpans::new(
        (&mut device, &mut pinned),
        at,
        space,
        &s.sets,
        s.atoms,
        (&s.weights, false),
    )
    .unwrap();
    let alone = BodySpans::new(
        (&mut Layout::new(), &mut Layout::new()),
        at,
        space,
        &s.sets,
        s.atoms,
        (&s.weights, false),
    )
    .unwrap();
    assert_eq!(body.bytes(), alone.bytes());
    assert_eq!(body.bytes(), (device.bytes(), pinned.bytes()));
    let k3 = K3Spans::new((&mut device, &mut pinned), at, s.orbitals, &s.sets, s.atoms).unwrap();
    let k3_alone = K3Spans::new(
        (&mut Layout::new(), &mut Layout::new()),
        at,
        s.orbitals,
        &s.sets,
        s.atoms,
    )
    .unwrap();
    let held = body.bytes();
    assert_eq!(k3.bytes(), (device.bytes(), pinned.bytes()));
    assert!(
        k3.bytes().0 >= held.0 + k3_alone.bytes().0 && k3.bytes().1 >= held.1 + k3_alone.bytes().1,
        "k3's {:?} bytes lie past the body's {held:?}, to {:?}",
        k3_alone.bytes(),
        k3.bytes()
    );
    assert!(
        k3.others().0 >= held.0 + k3_alone.others().0,
        "k3's passes start past the body's {held:?} bytes on every GPU, at {:?}",
        k3.others()
    );
    let held = k3.bytes();
    let response = ResponseSpans::averaged(
        (&mut device, &mut pinned),
        at,
        s.orbitals,
        &s.sets,
        (&s.weights, s.root),
        s.atoms,
    )
    .unwrap();
    assert_eq!(response.bytes(), (device.bytes(), pinned.bytes()));
    let books = ledger(response.bytes());
    let lease = books.lease("step");
    let _held_device = lease.device(0, Layout::new().span::<u8>(held.0));
    let _held_pinned = lease.pinned(0, Layout::new().span::<u8>(held.1));
    let _tenants = response.carve(&lease);
}

/// `casscf_cubic_roots`' path at a root: [`cp_layout`] past a
/// [`BodySpans::new`] in the same layouts, which then hold both.
#[test]
fn a_roots_cp_layout_lays_past_its_body() {
    let s = case();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let body = BodySpans::new(
        (&mut device, &mut pinned),
        (&s.dims, s.atoms),
        (s.orbitals.1, s.orbitals.2),
        &s.sets,
        s.atoms,
        (&s.weights, false),
    )
    .unwrap()
    .bytes();
    let at = (2 * 3 * s.atoms, (s.atoms, s.atoms), s.atoms);
    let lay = |layouts| {
        cp_layout(
            layouts,
            &s.dims,
            s.orbitals,
            &s.sets,
            (&s.weights, false, CpRun::Terms),
            at,
        )
    };
    let cp = lay((&mut device, &mut pinned)).unwrap();
    let alone = lay((&mut Layout::new(), &mut Layout::new())).unwrap();
    let (past, alone) = (
        (cp.device.bytes(), cp.pinned.bytes()),
        (alone.device.bytes(), alone.pinned.bytes()),
    );
    assert_eq!(past, (device.bytes(), pinned.bytes()));
    assert!(
        past.0 >= body.0 + alone.0 && past.1 >= body.1 + alone.1,
        "the CP tenants' {alone:?} bytes lie past the body's {body:?}, to {past:?}"
    );
}
