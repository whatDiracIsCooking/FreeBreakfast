//! `fb_mcscf::followed` (tier 4) at seeded orbitals and vectors, no CASSCF
//! (`docs/casscf_gradient.md`, "The overlaps of orbitals that follow the
//! nuclei", "The bars").
//!
//! Water in cc-pVDZ, distorted off every symmetry, two core and four active
//! orbitals random and orthonormal over its S, two random orthonormal
//! vectors of three α and two β electrons. Along a displacement the
//! orbitals are carried by `C (Cᵀ S C)^−½` and the vectors held, so the
//! orbitals' rotation and the CI's response are none and the overlap's whole
//! derivative is [`followed::frame_term`].

#![expect(clippy::disallowed_macros, reason = "a test's own host arrays")]

use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, Shell, rotate_aos, rotation_derivative};
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::dense::matmul;
use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core::types::Double3;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::testing;
use fb_integrals_host::s_overlap::overlap_mixed;
use fb_mcscf::followed::{Followed, LowdinSpans, Spans, best_fit, frame_term};
use fb_mcscf::nac;
use fb_mcscf::state_overlap::Space;

use crate::state_overlap_device::{carried, off_identity, placed};

/// The identity, the transpose, a rigid motion, and the term's two sums of
/// its largest element: the same sums in another order.
const EXACT: f64 = 1e-12;
/// The difference's step, bohr: its truncation, some 1e-6 of the
/// derivative, is over the overlaps' rounding across it.
const STEP: f64 = 2e-4;
const N_CORE: usize = 2;
const N_ACT: usize = 4;
const ROOTS: usize = 2;

/// One solution on the host.
#[derive(Clone)]
struct Point {
    molecule: Molecule,
    basis: BasisSet,
    /// `n_ao × (N_CORE + N_ACT)`.
    c: Vec<f64>,
    roots: Vec<f64>,
}

impl Point {
    /// `x` in place of the nuclei's coordinates, C and the roots kept.
    fn at(&self, x: &[f64]) -> Self {
        let mut atoms = self.molecule.atoms().to_vec();
        for (atom, x) in atoms.iter_mut().zip(x.as_chunks::<3>().0) {
            let [x, y, z] = *x;
            atom.position = Double3 { x, y, z };
        }
        let molecule = Molecule::new(atoms, 0, 1);
        let basis = placed(&molecule);
        Self {
            molecule,
            basis,
            ..self.clone()
        }
    }

    /// The nuclei's coordinates, bohr.
    fn x(&self) -> Vec<f64> {
        let positions = self.molecule.positions();
        positions.iter().flat_map(|p| [p.x, p.y, p.z]).collect()
    }

    /// Displaced by `by` along `v`, the orbitals carried.
    fn displaced(&self, v: &[f64], by: f64) -> Self {
        let x: Vec<f64> = self.x().iter().zip(v).map(|(x, v)| x + by * v).collect();
        let mut there = self.at(&x);
        there.c = carried(&self.c, &there.basis);
        there
    }

    /// Turned by `w` about the origin, its orbitals with it, then moved.
    fn turned(&self, w: [f64; 3], by: [f64; 3]) -> Self {
        // x, y and z turn as a p shell's functions do.
        let p = BasisSet::new(vec![Shell::zipped(1, &[1.0], &[1.0], Double3::default())]);
        let mut x = vec![0.0; 9];
        rotate_aos(&p, w, &self.x(), &mut x);
        x.iter_mut().enumerate().for_each(|(k, x)| *x += by[k % 3]);
        let mut there = self.at(&x);
        rotate_aos(&self.basis, w, &self.c, &mut there.c);
        there
    }
}

/// The strings, α then β.
fn strings() -> (StringSet, StringSet) {
    let [alpha, beta] = [3, 2].map(|n_e| StringSet::new(N_ACT, n_e).unwrap());
    (alpha, beta)
}

/// The seeded solution.
fn seeded(seed: u64) -> Point {
    let (alpha, beta) = strings();
    let dim = alpha.count() * beta.count();
    let mut x = Seeded::splitmix64(seed);
    let water = "3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n";
    let molecule = fb_io::xyz::parse_xyz(water, 0, 1).unwrap();
    let basis = placed(&molecule);
    let still = Point {
        c: Vec::new(),
        roots: x.orthogonal(dim)[..ROOTS * dim].to_vec(),
        molecule,
        basis,
    };
    let distorted: Vec<f64> = (still.x().iter().zip(x.uniform(9)))
        .map(|(x, by)| x + 0.2 * by)
        .collect();
    let mut point = still.at(&distorted);
    let n_ao = point.basis.nao_sphe() as usize;
    point.c = carried(&x.uniform(n_ao * (N_CORE + N_ACT)), &point.basis);
    point
}

/// O of `bra` and `ket` on gpu0, the bra's axes turned by `turn`.
fn overlaps(turn: [f64; 3], bra: &Point, ket: &Point) -> Vec<f64> {
    let (alpha, beta) = strings();
    let space = Space {
        n_core: N_CORE,
        alpha: &alpha,
        beta: &beta,
    };
    let n_ao = bra.basis.nao_sphe() as usize;
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let lwork = gpu.syevd_lwork(n_ao).unwrap();
    let ledger = testing::ledger(&[0]).unwrap();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let lowdin = [bra, ket].map(|_| LowdinSpans::new(&mut device, &mut pinned, n_ao, lwork));
    let spans = Spans::new(&mut device, &mut pinned, &space, n_ao, [ROOTS; 2]);
    let budget = ledger.budget("overlaps");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    let up = |x: &[f64]| testing::upload(&budget, 0, gpu.stream(), x).unwrap();
    let mut held = [bra, ket].map(|p| (up(&p.c), budget.device::<f64>(0, p.c.len()), up(&p.roots)));
    ledger.finish(&["overlaps"], &[vec![]]).unwrap();
    let lease = ledger.lease("overlaps");
    for ((spans, point), (c, orbitals, _)) in lowdin.into_iter().zip([bra, ket]).zip(&mut held) {
        let mut frame = spans.diagonalize(&gpu, &lease, &point.basis).unwrap();
        frame.orbitals(&gpu, c, orbitals).unwrap();
    }
    let on = |at: usize, basis| Followed {
        basis,
        orbitals: part(&held[at].1, 0, held[at].1.len()),
        roots: part(&held[at].2, 0, held[at].2.len()),
    };
    let mut out = vec![f64::NAN; ROOTS * ROOTS];
    let (a, b) = (on(0, &bra.basis), on(1, &ket.basis));
    spans
        .carve(&lease)
        .followed_overlaps(&gpu, &space, turn, &a, &b, &mut out)
        .unwrap();
    out
}

/// O at the best fit.
fn followed(bra: &Point, ket: &Point) -> Vec<f64> {
    overlaps(best_fit(&bra.molecule, &ket.molecule), bra, ket)
}

/// A pair's term.
struct Term {
    whole: Vec<f64>,
    /// With the shells' turn left out.
    still: Vec<f64>,
    /// `C_a (γᵀ − γ) C_aᵀ`, column-major.
    csf: Vec<f64>,
}

/// The term of the roots `bra` and `ket` of `point`.
fn term(point: &Point, bra: usize, ket: usize) -> Term {
    let sets = strings();
    let n_ao = point.basis.nao_sphe() as usize;
    let dim = sets.0.count() * sets.1.count();
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let lwork = gpu.syevd_lwork(n_ao).unwrap();
    let ledger = testing::ledger(&[0]).unwrap();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let spans = StringSpans::new(&mut device, &mut pinned, &sets, true);
    let lowdin = LowdinSpans::new(&mut device, &mut pinned, n_ao, lwork);
    let scratch = device.span::<f64>(nac::scratch_len(n_ao, N_ACT, dim));
    let budget = ledger.budget("term");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    let up = |x: &[f64]| testing::upload(&budget, 0, gpu.stream(), x).unwrap();
    let (c, roots) = (up(&point.c), up(&point.roots));
    let mut csf = budget.device::<f64>(0, n_ao * n_ao);
    let staging = budget.pinned::<f64>(0, n_ao * n_ao);
    ledger.finish(&["term"], &[vec![]]).unwrap();
    let lease = ledger.lease("term");
    let (alpha, beta) = spans.carve(gpu.stream(), &sets, &lease).unwrap();
    nac::csf_matrix(
        &gpu,
        (&alpha, &beta.unwrap()),
        (&part(&roots, bra * dim, dim), &part(&roots, ket * dim, dim)),
        (&part(&c, n_ao * N_CORE, n_ao * N_ACT), n_ao, N_ACT),
        &mut lease.device(0, scratch),
        &mut part_mut(&mut csf, 0, n_ao * n_ao),
    )
    .unwrap();
    let mut w = vec![f64::NAN; n_ao * n_ao];
    let mut frame = lowdin.diagonalize(&gpu, &lease, &point.basis).unwrap();
    let tau = frame.frame_matrix(&gpu, &csf, &mut w).unwrap();
    let [whole, still] = [tau, [0.0; 3]].map(|tau| {
        let mut out = vec![f64::NAN; 9];
        frame_term(&point.molecule, &point.basis, &w, tau, &mut out);
        out
    });
    let (csf, _) = testing::download_at(gpu.stream(), &csf, (0, n_ao * n_ao), staging).unwrap();
    Term { whole, still, csf }
}

/// What a turn of `point` about each axis gives `Σ γ_pq X_pq`, X the
/// orbitals' rotation: they turn with the molecule, `∂C = G_k C`, so
/// `X = Cᵀ S ∂C + ½ Cᵀ ∂S C = ½ Cᵀ (S G_k + G_k S) C`, and with the CSF
/// matrix M the sum is `−¼ Σ G_k ∘ (S M + M S)`.
fn rotated_response(point: &Point, csf: &[f64]) -> [f64; 3] {
    let n = point.basis.nao_sphe() as usize;
    let s = overlap_mixed(&point.basis, &point.basis);
    let (sm, ms) = (matmul(&s, csf, n, n, n), matmul(csf, &s, n, n, n));
    let both: Vec<f64> = sm.iter().zip(&ms).map(|(a, b)| -0.25 * (a + b)).collect();
    rotation_derivative(&point.basis, &both)
}

/// Of a point with itself O is the identity, the other order is the
/// transpose, and moving, turning or both of either point changes nothing,
/// nor is a point turned another. The controls: with the axes left the
/// laboratory's the turn changes it, and the two points' O is no identity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_followed_overlap_is_unchanged_by_a_rigid_motion() {
    let a = seeded(6761);
    let v: Vec<f64> = Seeded::splitmix64(6762).uniform(9);
    let b = a.displaced(&v, 0.3);
    let still = followed(&a, &b);
    assert!(off_identity(&still, ROOTS) > 1e-3, "{still:?}");

    let itself = off_identity(&followed(&a, &a), ROOTS);
    let back = followed(&b, &a);
    let back: Vec<f64> = (0..ROOTS * ROOTS)
        .map(|at| back[at / ROOTS + ROOTS * (at % ROOTS)])
        .collect();
    let transposed = max_abs_diff(&still, &back);
    let moved = b.turned([0.0; 3], [0.7, -1.3, 2.1]);
    let moved = max_abs_diff(&still, &followed(&a, &moved));
    let turned = b.turned([1.1, -0.4, 1.9], [0.7, -1.3, 2.1]);
    let of_ket = max_abs_diff(&still, &followed(&a, &turned));
    let of_bra = max_abs_diff(&still, &followed(&a.turned([-0.3, 0.9, 0.2], [0.0; 3]), &b));
    let near = a.turned([0.2, 0.1, -0.3], [0.0; 3]);
    let one = off_identity(&followed(&a, &near), ROOTS);
    println!(
        "itself {itself:.1e}, transposed {transposed:.1e}, moved {moved:.1e}, the ket turned \
         {of_ket:.1e}, the bra {of_bra:.1e}, beside itself turned {one:.1e}"
    );
    for off in [itself, transposed, moved, of_ket, of_bra, one] {
        assert!(off <= EXACT, "{off:e}");
    }
    let behind = off_identity(&overlaps([0.0; 3], &a, &near), ROOTS);
    println!("the axes left behind {behind:.1e}");
    assert!(behind > 1e-3, "{behind:e}");
}

/// The central difference of O(R, R ± h v) along two seeded directions is
/// the term's contraction with v, for both orders of the pair, within the
/// difference's own error: its spread between h and 2h, three times its
/// truncation, and ε / h. The term without the shells' turn misses by over
/// a hundred of those bars. The term sums to zero over the atoms within
/// 1e-12 of its largest element, and so does R × it with what the same turn
/// gives the coupling's other part, the orbitals' rotation
/// ([`rotated_response`]): a coupling at its solution leaves neither a
/// momentum nor an angular momentum.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_term_is_the_followed_overlaps_difference() {
    let a = seeded(6761);
    let x = a.x();
    for seed in [6763, 6764] {
        let v = Seeded::splitmix64(seed).uniform(9);
        let slope = |h: f64| -> Vec<f64> {
            let [plus, minus] = [h, -h].map(|by| followed(&a, &a.displaced(&v, by)));
            (plus.iter().zip(&minus))
                .map(|(p, m)| (p - m) / (2.0 * h))
                .collect()
        };
        let (once, twice) = (slope(STEP), slope(2.0 * STEP));
        for (bra, ket) in [(0, 1), (1, 0)] {
            let Term { whole, still, csf } = term(&a, bra, ket);
            let response = rotated_response(&a, &csf);
            let along = |d: &[f64]| d.iter().zip(&v).map(|(d, v)| d * v).sum::<f64>();
            let at = bra + ROOTS * ket;
            let bar = (once[at] - twice[at]).abs() + f64::EPSILON / STEP;
            let (off, missed) = (
                (along(&whole) - once[at]).abs(),
                (along(&still) - once[at]).abs(),
            );
            println!(
                "seed {seed} ({bra}, {ket}): the term {:.9e}, off the difference by {off:.1e} \
                 (bar {bar:.1e}); without the turn by {missed:.1e}",
                along(&whole)
            );
            assert!(off <= bar, "({bra}, {ket}): {off:e} over {bar:e}");
            assert!(missed > 100.0 * bar, "({bra}, {ket}): {missed:e}");
            for k in 0..3 {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let atoms = || (0..9).step_by(3);
                let sum: f64 = atoms().map(|a| whole[a + k]).sum();
                let moment: f64 = atoms()
                    .map(|a| x[a + i] * whole[a + j] - x[a + j] * whole[a + i])
                    .sum();
                let moment = moment + response[k];
                println!(
                    "  axis {k}: Σ_A {sum:.1e}, Σ_A R × {moment:.1e} of {:.1e}",
                    response[k]
                );
                assert!(sum.abs() <= EXACT * max_abs(&whole), "axis {k}: {sum:e}");
                assert!(
                    moment.abs() <= EXACT * max_abs(&whole),
                    "axis {k}: {moment:e}"
                );
            }
        }
    }
}
