//! The effective Hamiltonian and the energy (#6323), complete spaces:
//!
//! - **at seeded random amplitudes** on `h2o_sym`, every LMO in the region:
//!   the matrix is `reference/dense.py`'s but for a scalar, the nuclear
//!   repulsion and the frozen orbitals' energy, added up here; and the energy
//!   at a random CI vector is its;
//! - **with LMOs left out** whose amplitudes with an active label are zero,
//!   the total is the one of the whole region: what the smaller region does
//!   not have is in `⟨0|H|0⟩` and in the closed-shell energy, once;
//! - **at no amplitudes** the reference's CI vector is a right eigenvector
//!   with the CASSCF's energy, on every case.

use fb_dlpno_ccsd::energy::{Amplitudes as ClosedShell, Equations};
use fb_dlpno_ccsd::linalg::{matmul, transposed};
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ic_mr_ccsd::effective::{Corrections, Effective, Hamiltonian};
use fb_dlpno_ic_mr_ccsd::execute::{Amplitudes, Sizes};
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, dense, load, names, reference_dir};
use fb_dlpno_ic_mr_ccsd::plan::{Class, Plan, Space, committed};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::{Region, Regions};
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::rhf::core_hamiltonian;
use fb_io::npy::read_npy;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The matrix against the dense one, of its norm.
const MATRIX_BAR: f64 = 1e-10;
/// The energy, and the scalar, against the dense ones, hartree.
const ENERGY_BAR: f64 = 1e-10;
/// The reference as an eigenvector, hartree.
const REFERENCE_BAR: f64 = 1e-8;

struct Case {
    golden: Reference,
    casscf: Casscf,
    plan: Plan,
}

impl Case {
    fn new(name: &str) -> Case {
        let golden = load(name).unwrap();
        let casscf = Casscf::new(&golden).unwrap();
        let plan = committed().unwrap();
        Case {
            golden,
            casscf,
            plan,
        }
    }

    /// The regions of these LMOs, every space complete.
    fn regions<const N: usize>(&self, members: [&[usize]; N]) -> [Region; N] {
        let thresholds = MrThresholds::zero().ccsd.mp2;
        let molecule = &self.golden.molecule.molecule;
        let regions = Regions::new(&self.casscf, molecule, &thresholds).unwrap();
        members.map(|x| regions.region(x).unwrap())
    }

    fn effective(&self, region: &Region) -> Effective {
        Effective::new(&self.plan, &self.casscf, region).unwrap()
    }

    fn every_lmo(&self) -> Vec<usize> {
        (0..self.golden.n_core).collect()
    }

    /// `E_CCSD` as the solver has it: the `ia` and `Sijrs` of `region`, which
    /// has every LMO, in ccsd's own spaces.
    fn e_ccsd(&self, region: &Region, t: &Amplitudes) -> f64 {
        let orbitals = &self.casscf.orbitals;
        let thresholds = MrThresholds::zero().ccsd;
        let pairs = classify(orbitals, &thresholds).unwrap();
        let like = transform_vv(orbitals, &pairs.domains);
        let equations = Equations::new(orbitals, &pairs, &like, &thresholds).unwrap();
        let (nc, nv) = (region.members.len(), region.virtuals.len());
        let into = |space: &Virtuals, x: &[f64], columns: usize| {
            let carry = region.carry_out(space, &orbitals.paos);
            matmul(&carry, (space.len(), nv), false, x, (nv, columns), false)
        };
        let t1 = (0..nc).map(|i| {
            let row: Vec<f64> = (0..nv).map(|a| t[&Class::Ia][i + nc * a]).collect();
            into(&equations.bases.single[i], &row, 1)
        });
        let pairs = equations.bases.pairs.iter().zip(&equations.bases.pair);
        let t2 = pairs.map(|(&[i, j], space)| {
            let pair = t[&Class::Sijrs].iter().skip(i + nc * j).step_by(nc * nc);
            let pair: Vec<f64> = pair.map(|x| 2.0 * x).collect();
            let half = transposed(&into(space, &pair, nv), (space.len(), nv));
            transposed(&into(space, &half, space.len()), (space.len(), space.len()))
        });
        equations.energy(&ClosedShell {
            t1: t1.collect(),
            t2: t2.collect(),
        })
    }
}

fn sizes(region: &Region) -> Sizes {
    Sizes {
        core: region.members.len(),
        active: region.n_active,
        virtuals: region.virtuals.len(),
    }
}

fn length(sizes: Sizes, axis: Option<Space>) -> usize {
    axis.map_or(2, |x| sizes.of(x))
}

/// `t` with the class's axes over `turn`'s columns, one matrix a space.
fn turned(t: &[f64], class: Class, sizes: Sizes, turn: &dyn Fn(Space) -> Vec<f64>) -> Vec<f64> {
    let mut t = t.to_vec();
    for axis in class.axes() {
        let n = length(sizes, axis);
        let rest = t.len() / n;
        // (p, rest) → (rest, p'), so every axis once is all in order.
        if let Some(space) = axis {
            t = matmul(&turn(space), (n, n), true, &t, (n, rest), false);
        }
        t = transposed(&t, (n, rest));
    }
    t
}

/// Every class, uniform in ±`scale`, with the symmetry of the three that
/// have one.
fn random(sizes: Sizes, scale: f64) -> Amplitudes {
    let mut rng = XorShiftRng::seed_from_u64(6323);
    let class = |class: Class| {
        let mut t: Vec<f64> = (0..sizes.elements(class))
            .map(|_| scale * (2.0 * rng.random::<f64>() - 1.0))
            .collect();
        if matches!(class, Class::Sijrs | Class::Srs | Class::Sij) {
            let [n, _, m, _] = class.axes()[..] else {
                unreachable!("four axes")
            };
            let (n, m) = (length(sizes, n), length(sizes, m));
            let swapped = |at: usize| {
                let (i, j, r, s) = (at % n, at / n % n, at / (n * n) % m, at / (n * n * m));
                j + n * (i + n * (s + m * r))
            };
            t = (0..t.len())
                .map(|at| 0.5 * (t[at] + t[swapped(at)]))
                .collect();
        }
        (class, t)
    };
    Class::ALL.map(class).into()
}

/// A tensor's elements whose every core label is one of `members`, in order,
/// or all of them, the others zero.
fn of_members(t: &Amplitudes, sizes: Sizes, members: &[usize], cut: bool) -> Amplitudes {
    let inside = |class: Class, mut at: usize| {
        class.axes().into_iter().all(|axis| {
            let n = length(sizes, axis);
            let index = at % n;
            at /= n;
            axis != Some(Space::Core) || members.contains(&index)
        })
    };
    t.iter()
        .map(|(&class, t)| {
            let t = t.iter().enumerate();
            let kept = t.filter_map(|(at, &x)| match (inside(class, at), cut) {
                (true, _) => Some(x),
                (false, true) => None,
                (false, false) => Some(0.0),
            });
            (class, kept.collect())
        })
        .collect()
}

fn norm(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The whole matrix, hartree, and its scalar part taken out.
fn split(h: &[f64]) -> (f64, Vec<f64>) {
    let n = h.len().isqrt();
    let scalar = h.iter().step_by(n + 1).sum::<f64>() / n as f64;
    let mut rest = h.to_vec();
    rest.iter_mut().step_by(n + 1).for_each(|x| *x -= scalar);
    (scalar, rest)
}

fn whole(h: &Hamiltonian) -> Vec<f64> {
    let mut out = h.active.clone();
    let n = out.len().isqrt();
    out.iter_mut()
        .step_by(n + 1)
        .for_each(|x| *x += h.e_ref + h.e_ccsd);
    out
}

/// `E_nuc` and the frozen orbitals' energy: `dense.py`'s matrix is without.
fn frozen_energy(golden: &Reference) -> f64 {
    let (basis, aux) = (
        golden.molecule.basis().unwrap(),
        golden.molecule.aux_basis().unwrap(),
    );
    let (c, nao, n) = (golden.frozen(), golden.nao, golden.n_frozen);
    let mut d = matmul(c, (nao, n), false, c, (nao, n), true);
    d.iter_mut().for_each(|x| *x *= 2.0);
    let h = core_hamiltonian(&basis, &golden.molecule.molecule);
    let (j, k) = jk(&Fit::new(&basis, &aux).unwrap(), &d);
    let twice = (0..d.len()).map(|at| d[at] * (h[at] + 0.5 * (j[at] - 0.5 * k[at])));
    golden.e_nuc + twice.sum::<f64>()
}

#[test]
fn at_random_amplitudes_it_is_the_dense_one() {
    let case = Case::new("h2o_sym");
    let (golden, casscf) = (&case.golden, &case.casscf);
    let folder = reference_dir().join("h2o_sym").join("random");
    let read = |name: &str| read_npy(&folder.join(format!("{name}.npy"))).unwrap().data;
    let [region] = case.regions([&case.every_lmo()]);
    let effective = case.effective(&region);

    // The golden's canonical orbitals by the region's.
    let nao = golden.nao;
    let s = &casscf.orbitals.reference.s;
    let turn = |space: Space| {
        let (from, to) = match space {
            Space::Core => (golden.core(), Space::Core),
            Space::Active => (golden.active(), Space::Active),
            Space::Virtual => (golden.virtuals(), Space::Virtual),
        };
        let to = region.range(to);
        let to = &region.coefficients[nao * to.start..nao * to.end];
        let n = from.len() / nao;
        let half = matmul(s, (nao, nao), false, to, (nao, n), false);
        matmul(from, (nao, n), true, &half, (nao, n), false)
    };
    let amplitudes: Amplitudes = Class::ALL
        .map(|class| {
            let t = read(&format!("t_{}", class.name()));
            (class, turned(&t, class, sizes(&region), &turn))
        })
        .into();
    let made = effective
        .at(&amplitudes, case.e_ccsd(&region, &amplitudes))
        .unwrap();

    // The dense one has the β string fastest.
    let (n_a, n_b) = casscf.space.shape();
    let size = n_a * n_b;
    let flat = |d: usize| d / n_a + n_b * (d % n_a);
    let raw = read("heff");
    let want: Vec<f64> = (0..size * size)
        .map(|at| raw[flat(at % size) + size * flat(at / size)])
        .collect();
    let ((scalar, ours), (golden_scalar, theirs)) = (split(&whole(&made)), split(&want));
    let miss = norm(ours.iter().zip(&theirs).map(|(a, b)| a - b)) / norm(theirs);
    let scalar_miss = scalar - golden_scalar - frozen_energy(golden);
    println!("H_eff {miss:.1e} of its norm, its scalar {scalar_miss:.1e} hartree");
    assert!(miss < MATRIX_BAR, "{miss:e}");
    assert!(scalar_miss.abs() < ENERGY_BAR, "{scalar_miss:e}");

    let ci = read("ci");
    let golden_energy = dense("h2o_sym").unwrap()["random_energy"].as_f64().unwrap();
    let energy = made.energy(&ci, Corrections::default());
    let off = energy.total() - golden_energy;
    println!("{energy:.6?}\nE {:.12}, off {off:.1e}", energy.total());
    assert!(off.abs() < ENERGY_BAR, "{off:e}");
    assert_eq!(energy.correlation(), energy.e_ccsd + energy.e_active);
}

/// Each correction is added once, and apart from the rest.
#[test]
fn the_corrections_are_apart() {
    let made = Hamiltonian {
        e_ref: -100.0,
        e_ccsd: -10.0,
        active: vec![-1.0],
    };
    let corrections = Corrections {
        e_weak: -0.5,
        delta_e_pno: -0.25,
        delta_e_crude: -0.125,
        delta_e_dip: -0.0625,
        delta_e_active: -0.03125,
    };
    let energy = made.energy(&[1.0], corrections);
    assert_eq!(energy.uncorrected(), -111.0);
    assert_eq!(energy.total(), -111.96875);
    assert_eq!(energy.correlation(), -11.96875);
    assert_eq!(made.root(&[1.0]).unwrap(), (-111.0, vec![1.0]));
}

/// A smaller region against the whole one at the same amplitudes, those with
/// an active label zero outside it. The pairs outside have theirs in
/// `E_CCSD` alone.
#[test]
fn a_smaller_region_leaves_the_scalar_right() {
    for (name, members) in [
        ("h2o_sym", &[1][..]),
        ("h2o_sym", &[]),
        ("ethylene_90", &[0, 3]),
    ] {
        let case = Case::new(name);
        let [region, part] = case.regions([&case.every_lmo(), members]);
        assert_eq!(region.virtuals, part.virtuals, "one basis for the two");
        let every = random(sizes(&region), 0.05);
        let inside = of_members(&every, sizes(&region), members, false);
        let e_ccsd = case.e_ccsd(&region, &inside);
        let from_whole = case.effective(&region).at(&inside, e_ccsd).unwrap();
        let cut = of_members(&every, sizes(&region), members, true);
        let from_part = case.effective(&part).at(&cut, e_ccsd).unwrap();

        let (a, b) = (whole(&from_whole), whole(&from_part));
        let off = a
            .iter()
            .zip(&b)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        println!("{name} {members:?}: E_CCSD {e_ccsd:.6}, H_eff {off:.1e} hartree");
        assert!(off < ENERGY_BAR, "{name} {members:?}: {off:e}");
    }
}

/// With every LMO in the region, with one and with none.
#[test]
fn at_no_amplitudes_the_reference_is_its_eigenvector() {
    for name in names().unwrap() {
        let case = Case::new(&name);
        let ci = &case.casscf.ci;
        let every = case.every_lmo();
        let mut lists = vec![&every[..], &every[..1]];
        if case.golden.n_active > 0 {
            lists.push(&[]);
        }
        for members in lists {
            let [region] = case.regions([members]);
            let sizes = sizes(&region);
            let none = Class::ALL.map(|class| (class, vec![0.0; sizes.elements(class)]));
            let made = case.effective(&region).at(&none.into(), 0.0).unwrap();
            let energy = made.energy(ci, Corrections::default()).total();
            let n = ci.len();
            let applied = matmul(&whole(&made), (n, n), false, ci, (n, 1), false);
            let residual = norm(applied.iter().zip(ci).map(|(x, c)| x - energy * c));
            let (root, vector) = made.root(ci).unwrap();
            let overlap: f64 = vector.iter().zip(ci).map(|(x, y)| x * y).sum();
            let (e, r) = (energy - case.golden.e_ref, root - case.golden.e_ref);
            println!(
                "{name:16} {:2} LMOs: E {e:.1e}, root {r:.1e}, H c − E c {residual:.1e}, \
                 1 − ⟨c|c⁰⟩ {:.1e}",
                members.len(),
                1.0 - overlap
            );
            let worst = e.abs().max(r.abs()).max(residual);
            assert!(worst < REFERENCE_BAR, "{name}, {members:?}: {worst:e}");
        }
    }
}
