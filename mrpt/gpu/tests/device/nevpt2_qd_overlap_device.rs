//! The QD states' overlap across a step (tier 4):
//! `fb_mrpt::nevpt2::qd::state_overlaps` over
//! `fb_mcscf::followed::Tenants::followed_overlaps`
//! (`docs/nevpt2_gradient.md`, "The states' overlap across a step").
//!
//! Two points of water in cc-pVDZ, no solve: one core and four active
//! orbitals, random and orthonormal over the Löwdin AOs at the first point
//! and pushed off them at the second, three random orthonormal CI vectors of
//! two α and two β electrons and a random orthogonal R a point.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own host arrays, not a step's body"
)]

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::strings::StringSet;
use fb_core::dense::matmul;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_core_gpu::testing;
use fb_mcscf::followed::{Followed, Spans, best_fit};
use fb_mcscf::state_overlap::Space;
use fb_mrpt::nevpt2::qd::state_overlaps;

/// The same sums in another order, and a point against itself.
const EXACT: f64 = 1e-12;
const N_CORE: usize = 1;
const N_ACT: usize = 4;
const ROOTS: usize = 3;

/// One point on the host.
struct Point {
    molecule: Molecule,
    basis: BasisSet,
    /// `S^½ C`, `n_ao × (N_CORE + N_ACT)`.
    orbitals: Vec<f64>,
    /// The CASSCF roots' vectors, one after another.
    roots: Vec<f64>,
    /// H_eff's eigenvectors, column I at `I ROOTS`.
    r: Vec<f64>,
}

/// The seeded two points.
fn points() -> [Point; 2] {
    let mut x = Seeded::splitmix64(7760);
    let half = StringSet::new(N_ACT, N_ACT / 2).unwrap();
    let dim = half.count().pow(2);
    let [mut a, mut b] = [
        "3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n",
        "3\n\nO 0 0.02 0.01\nH 0.05 0.80 0.55\nH 0 -0.74 0.63\n",
    ]
    .map(|xyz| {
        let molecule = fb_io::xyz::parse_xyz(xyz, 0, 1).unwrap();
        let set = fb_io::basis::resolve_basis("cc-pvdz").unwrap();
        let basis = set.primitive_normalized().place(&molecule).unwrap();
        Point {
            molecule,
            basis,
            orbitals: Vec::new(),
            roots: x.orthogonal(dim)[..ROOTS * dim].to_vec(),
            r: x.orthogonal(ROOTS),
        }
    });
    let n_ao = a.basis.nao_sphe() as usize;
    let len = n_ao * (N_CORE + N_ACT);
    a.orbitals = x.orthogonal(n_ao)[..len].to_vec();
    b.orbitals = (a.orbitals.iter().zip(x.uniform(len)))
        .map(|(c, by)| c + 0.1 * by)
        .collect();
    [a, b]
}

/// The followed overlaps of the vectors `bra` over `a`'s orbitals and `ket`
/// over `b`'s, on gpu0.
fn followed(a: &Point, b: &Point, bra: &[f64], ket: &[f64]) -> Vec<f64> {
    let half = StringSet::new(N_ACT, N_ACT / 2).unwrap();
    let space = Space {
        n_core: N_CORE,
        alpha: &half,
        beta: &half,
    };
    let n_ao = a.basis.nao_sphe() as usize;
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let ledger = testing::ledger(&[0]).unwrap();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let spans = Spans::new(&mut device, &mut pinned, &space, n_ao, [ROOTS; 2]);
    let budget = ledger.budget("overlaps");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    let up = |x: &[f64]| testing::upload(&budget, 0, gpu.stream(), x).unwrap();
    let held = [(a, bra), (b, ket)].map(|(p, v)| (up(&p.orbitals), up(v)));
    ledger.finish(&["overlaps"], &[vec![]]).unwrap();
    let lease = ledger.lease("overlaps");
    let on = |at: usize, basis| Followed {
        basis,
        orbitals: part(&held[at].0, 0, held[at].0.len()),
        roots: part(&held[at].1, 0, held[at].1.len()),
    };
    let turn = best_fit(&a.molecule, &b.molecule);
    let mut out = vec![f64::NAN; ROOTS * ROOTS];
    let (bra, ket) = (on(0, &a.basis), on(1, &b.basis));
    spans
        .carve(&lease)
        .followed_overlaps(&gpu, &space, turn, &bra, &ket, &mut out)
        .unwrap();
    out
}

/// The identity over the states.
fn identity() -> Vec<f64> {
    (0..ROOTS * ROOTS)
        .map(|at| f64::from(u8::from(at % (ROOTS + 1) == 0)))
        .collect()
}

/// The overlap of the QD states is the followed overlap of the model
/// functions Σ_M |M⟩ R_MI themselves, formed as CI vectors, and of a point
/// with itself the identity. The controls: the two points' is no identity,
/// and either point's R left out is seen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_overlap_is_the_model_functions_own() {
    let [a, b] = points();
    let model = |p: &Point| matmul(&p.roots, &p.r, p.roots.len() / ROOTS, ROOTS, ROOTS);
    let roots = followed(&a, &b, &a.roots, &b.roots);
    let s = state_overlaps(&roots, &a.r, &b.r);
    let off = max_abs_diff(&s, &followed(&a, &b, &model(&a), &model(&b)));
    // The first point's alone: the second's orbitals are not orthonormal.
    let itself = followed(&a, &a, &a.roots, &a.roots);
    let still = identity();
    let one = max_abs_diff(&state_overlaps(&itself, &a.r, &a.r), &still);
    println!("off the model functions' by {off:.1e}, itself off the identity by {one:.1e}: {s:?}");
    assert!(off <= EXACT, "{off:e}");
    assert!(one <= EXACT, "{one:e}");

    assert!(max_abs_diff(&s, &still) > 1e-2, "{s:?}");
    for (bra, ket) in [(&still, &b.r), (&a.r, &still)] {
        let missed = max_abs_diff(&s, &state_overlaps(&roots, bra, ket));
        assert!(missed > 1e-2, "{missed:e}");
    }
}
