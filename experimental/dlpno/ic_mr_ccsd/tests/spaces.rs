//! The natural orbitals of every class (#6324):
//!
//! - **at zero thresholds** every space spans its domain and `ΔE_PNO` is
//!   zero; and the density of every space of `ethylene_90`, ccsd's PNO(ij)
//!   too, is the dense one, `reference/dense.py`'s, over the same LMOs;
//! - **at the defaults** on `butene` every space is orthonormal, within the
//!   region's virtual orbitals and within that of a lower cutoff, and the
//!   closed-shell equations run in them;
//! - **near a cutoff of zero** V(ij) is still whole;
//! - **at given sizes** they are the ones the cutoffs that gave the sizes make;
//! - without active orbitals the closed-shell equations are ccsd's own.

use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, eigh, matmul};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_ccsd::transform_vv::{PairIntegrals, transform_vv};
use fb_dlpno_ic_mr_ccsd::basis::{Basis, Family, Metric};
use fb_dlpno_ic_mr_ccsd::first_order::{FirstOrder, Part};
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, load, reference_dir};
use fb_dlpno_ic_mr_ccsd::plan;
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::Regions;
use fb_dlpno_ic_mr_ccsd::spaces::{Counts, Spaces, carried, densities};
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;
use fb_dlpno_mp2::pno::{amplitudes, pair_density};
use fb_io::npy::read_npy;

/// Overlaps of orthonormal orbitals against 1.
const ONE_BAR: f64 = 1e-11;
/// One space within another.
const WITHIN_BAR: f64 = 1e-10;
/// A density against the dense one, electrons.
const DENSITY_BAR: f64 = 1e-9;
/// A first-order energy made twice, hartree.
const ENERGY_BAR: f64 = 1e-12;

struct Case {
    golden: Reference,
    casscf: Casscf,
    thresholds: MrThresholds,
    basis: Basis,
    first: FirstOrder,
    pairs: Pairs,
}

impl Case {
    fn new(name: &str, thresholds: MrThresholds) -> Case {
        let golden = load(name).unwrap();
        let casscf = Casscf::new(&golden).unwrap();
        let plan = plan::committed().unwrap();
        let basis = Metric::new(&plan, &casscf.space)
            .basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)
            .unwrap();
        let molecule = &golden.molecule.molecule;
        let regions = Regions::new(&casscf, molecule, &thresholds.ccsd.mp2).unwrap();
        let first = FirstOrder::new(&plan, &regions, &basis, &thresholds).unwrap();
        Case {
            pairs: classify(&casscf.orbitals, &thresholds.ccsd).unwrap(),
            golden,
            thresholds,
            basis,
            first,
            casscf,
        }
    }

    /// At this `t_cut_pno`, the rest as it is.
    fn spaces(&self, t_cut_pno: f64) -> Spaces {
        let mut thresholds = self.thresholds.ccsd;
        thresholds.mp2.t_cut_pno = t_cut_pno;
        let orbitals = &self.casscf.orbitals;
        Spaces::new(orbitals, &self.pairs, &self.basis, &self.first, &thresholds).unwrap()
    }
}

/// The parts that have a space, each with its part in the domain.
fn cut<'a>(case: &'a Case, spaces: &'a Spaces) -> impl Iterator<Item = (&'a Part, &'a Part)> {
    assert_eq!(case.first.parts.len(), spaces.parts.len());
    let pairs = case.first.parts.iter().zip(&spaces.parts);
    pairs.filter(|(domain, space)| {
        assert_eq!(
            (domain.key.family(), &domain.lmos),
            (space.key.family(), &space.lmos)
        );
        space.key.family().virtuals() > 0
    })
}

/// The largest element of `S Sᵀ − 1`, S the `n × m` overlaps: how far the n
/// orbitals are from lying within the m.
fn outside(s: &[f64], n: usize) -> f64 {
    let m = s.len() / n.max(1);
    let gram = matmul(s, (n, m), false, s, (n, m), true);
    let one = |at| if at % (n + 1) == 0 { 1.0 } else { 0.0 };
    let off = gram.iter().enumerate().map(|(at, x)| (x - one(at)).abs());
    off.fold(0.0, f64::max)
}

#[test]
fn at_zero_thresholds_every_space_is_its_domain() {
    for name in ["h2o_sym", "ethylene_90"] {
        let case = Case::new(name, MrThresholds::zero());
        let spaces = case.spaces(0.0);
        let paos = &case.casscf.orbitals.paos;
        let mut worst: f64 = 0.0;
        for (domain, space) in cut(&case, &spaces) {
            let n = domain.virtuals.len();
            assert_eq!((space.virtuals.len(), n), (n, case.golden.n_virtual));
            let s = domain.virtuals.overlap(&space.virtuals, paos);
            worst = worst.max(outside(&s, n));
        }
        println!("{name}: S Sᵀ − 1 {worst:.1e}");
        assert!(worst < ONE_BAR, "{name}: {worst:e}");
        for (class, energy) in &spaces.delta_e_pno {
            println!("{name}: ΔE_PNO {class:?} {energy:.1e}");
            assert!(energy.abs() < ENERGY_BAR, "{name}, {class:?}: {energy:e}");
        }
        if name == "ethylene_90" {
            the_densities_are_the_dense_ones(&case);
        }
    }
}

/// Over the golden's own virtual orbitals. The golden's LMOs are in an order
/// and of signs of their own, so each is found by its overlap.
fn the_densities_are_the_dense_ones(case: &Case) {
    let (golden, orbitals) = (&case.golden, &case.casscf.orbitals);
    let (nao, nv, nc) = (golden.nao, golden.n_virtual, golden.n_core);
    let read = |what: &str| {
        let path = reference_dir().join(format!("ethylene_90/densities/{what}.npy"));
        read_npy(&path).unwrap()
    };
    let s = &orbitals.reference.s;
    // Xᵀ S Y.
    let overlap = |x: &[f64], y: &[f64]| {
        let (nx, ny) = (x.len() / nao, y.len() / nao);
        let sy = matmul(s, (nao, nao), false, y, (nao, ny), false);
        matmul(x, (nao, nx), true, &sy, (nao, ny), false)
    };
    let u = read("lmos").data;
    let theirs = matmul(golden.core(), (nao, nc), false, &u, (nc, nc), false);
    let between = overlap(&orbitals.lmos.coefficients, &theirs);
    let named: Vec<usize> = (0..nc)
        .map(|i| {
            let same = |&j: &usize| (between[i + nc * j].abs() - 1.0).abs() < 1e-8;
            (0..nc).find(same).expect("the same LMOs")
        })
        .collect();

    // C_dense^T S C of a space, and with it a density over the golden's.
    let turned = |space: &Virtuals, density: &[f64]| {
        let np = space.paos.len();
        let columns: Vec<f64> = (space.paos.iter())
            .flat_map(|&p| orbitals.paos.coefficients[nao * p..][..nao].to_vec())
            .collect();
        let dims = (np, space.len());
        let c = matmul(&columns, (nao, np), false, &space.q, dims, false);
        carried(2, &overlap(golden.virtuals(), &c), space.len(), density)
    };
    let mut seen = 0;
    let mut check = |class: &str, lmos: &[usize], density: Vec<f64>| {
        let mut lmos: Vec<usize> = lmos.iter().map(|&i| named[i]).collect();
        lmos.sort_unstable();
        let key = match lmos[..] {
            [] => 0,
            [i] => i,
            [i, j] => i + j * (j + 1) / 2,
            _ => unreachable!("at most a pair"),
        };
        let golden = |class: &str| read(class).data[nv * nv * key..][..nv * nv].to_vec();
        let mut there = golden(class);
        if class == "Sijr" {
            // V(ij)'s has PNO(ij)'s in it.
            add(&mut there, 1.0, &golden("Sijrs"));
        }
        let off = density.iter().zip(&there).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0, f64::max);
        let electrons: f64 = there.iter().step_by(nv + 1).sum();
        println!("{class:5} {lmos:?}: {electrons:.3e} electrons, off {off:.1e}");
        assert!(off < DENSITY_BAR, "{class} {lmos:?}: {off:e}");
        seen += 1;
    };
    let made = densities(orbitals, &case.pairs, &case.basis, &case.first);
    for (part, density) in case.first.parts.iter().zip(&made) {
        let family = part.key.family();
        if family.virtuals() == 0 {
            assert!(density.is_empty());
            continue;
        }
        let of_pair = family == Family::Sijr && part.lmos.len() == 1;
        let lmos = if of_pair {
            part.lmos.repeat(2)
        } else {
            part.lmos.clone()
        };
        check(
            &format!("{family:?}"),
            &lmos,
            turned(&part.virtuals, density),
        );
    }
    for state in &case.pairs.states {
        let ([i, j], domain) = (state.pair, &state.domain);
        let f = &orbitals.fock_diagonal;
        let t = amplitudes(&state.exchange, &domain.energies, f[i], f[j]);
        let density = pair_density(&t, domain.len(), i == j);
        let space = Virtuals::new(
            &orbitals.paos,
            domain.paos.clone(),
            domain.transform.clone(),
        );
        check("Sijrs", &[i, j], turned(&space, &density));
    }
    let pairs = nc * (nc + 1) / 2;
    assert_eq!(seen, 2 * pairs + 2 * nc + 2);
}

/// Every space of the active classes, and the singles and pair spaces of
/// `equations`.
fn all<'a>(case: &'a Case, spaces: &'a Spaces, equations: &'a Equations) -> Vec<&'a Virtuals> {
    let active = cut(case, spaces).map(|(_, space)| &space.virtuals);
    let closed = equations.bases.single.iter().chain(&equations.bases.pair);
    active.chain(closed).collect()
}

#[test]
fn at_the_defaults_the_spaces_are_nested_and_the_closed_shell_part_runs() {
    let defaults = MrThresholds::default();
    let mut case = Case::new("butene", defaults);
    let regions = Regions::new(
        &case.casscf,
        &case.golden.molecule.molecule,
        &defaults.ccsd.mp2,
    );
    let region = regions.unwrap().region(&case.first.region).unwrap();
    let mut made = Vec::new();
    for t_cut_pno in [1e-6, 1e-7, 1e-8] {
        let mut thresholds = defaults;
        thresholds.ccsd.mp2.t_cut_pno = t_cut_pno;
        case.thresholds = thresholds;
        let orbitals = &case.casscf.orbitals;
        case.pairs = classify(orbitals, &thresholds.ccsd).unwrap();
        let spaces = case.spaces(t_cut_pno);
        let like = transform_vv(orbitals, &case.pairs.domains);
        let equations = spaces
            .equations(orbitals, &case.pairs, &like, &thresholds.ccsd)
            .unwrap();
        for family in Family::ALL {
            let sizes = cut(&case, &spaces).filter(|(_, x)| x.key.family() == family);
            let sizes: Vec<usize> = sizes.map(|(_, x)| x.virtuals.len()).collect();
            if let (Some(least), Some(most)) = (sizes.iter().min(), sizes.iter().max()) {
                let mean = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;
                println!("{t_cut_pno:e} {family:?}: {mean:.1}, {least} to {most}");
            }
        }
        println!("{t_cut_pno:e} ΔE_PNO {:?}", spaces.delta_e_pno);
        let whole = densities(orbitals, &case.pairs, &case.basis, &case.first);
        for (part, density) in spaces.parts.iter().zip(&whole) {
            // A one-virtual space of singles at 0.03 of the cutoff.
            let least = match part.key.family() {
                Family::Sir | Family::Sr | Family::Sijr => 0.03 * t_cut_pno,
                _ => t_cut_pno,
            };
            let (occupations, _) = eigh(density, density.len().isqrt()).unwrap();
            let count = occupations.iter().filter(|&&n| n >= least).count();
            assert_eq!(part.key.virtuals(), count, "{:?} {:?}", part.key, part.lmos);
        }
        if t_cut_pno == defaults.ccsd.mp2.t_cut_pno {
            for (i, single) in equations.bases.single.iter().enumerate() {
                let part = spaces.part(Family::Sir, &[i]).unwrap();
                assert_eq!(*single, part.virtuals, "V({i}) is the singles space");
            }
            runs(&case, &equations, &like);
        }
        made.push((spaces, equations));
    }

    let paos = &case.casscf.orbitals.paos;
    let (mut one, mut within, mut nested) = (0.0f64, 0.0f64, 0.0f64);
    let sets: Vec<Vec<&Virtuals>> = made.iter().map(|(s, e)| all(&case, s, e)).collect();
    for (at, set) in sets.iter().enumerate() {
        for (k, space) in set.iter().enumerate() {
            let n = space.len();
            let s = space.overlap(space, paos);
            let unit = |at| if at % (n + 1) == 0 { 1.0 } else { 0.0 };
            for (at, x) in s.iter().enumerate() {
                one = one.max((x - unit(at)).abs());
            }
            within = within.max(outside(&region.carry_out(space, paos), n));
            if let Some(lower) = sets.get(at + 1) {
                assert!(n <= lower[k].len());
                nested = nested.max(outside(&space.overlap(lower[k], paos), n));
            }
        }
    }
    println!("orthonormal {one:.1e}, within the region {within:.1e}, nested {nested:.1e}");
    assert!(one < ONE_BAR, "{one:e}");
    assert!(within < WITHIN_BAR, "{within:e}");
    assert!(nested < WITHIN_BAR, "{nested:e}");
}

/// One residual at the pairs' semicanonical amplitudes and no singles. The
/// doubles' does not depend on the singles spaces then, and is ccsd's own.
fn runs(case: &Case, equations: &Equations, like: &PairIntegrals) {
    let (orbitals, pairs) = (&case.casscf.orbitals, &case.pairs);
    let own = Equations::new(orbitals, pairs, like, &case.thresholds.ccsd).unwrap();
    let at_start = |equations: &Equations| {
        let single = equations.bases.single.iter();
        equations.residual(&Amplitudes {
            t1: single.map(|x| vec![0.0; x.len()]).collect(),
            t2: (0..pairs.states.len())
                .map(|p| pairs.amplitudes(orbitals, p))
                .collect(),
        })
    };
    let (r, r_own) = (at_start(equations), at_start(&own));
    assert_eq!(r.t2, r_own.t2);
    for ((r, own), space) in r.t1.iter().zip(&r_own.t1).zip(&equations.bases.single) {
        let norm = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
        println!(
            "singles {}: {:.4e}, ccsd's {:.4e}",
            r.len(),
            norm(r),
            norm(own)
        );
        assert_eq!(r.len(), space.len());
        assert!(r.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn without_active_orbitals_the_equations_are_ccsds() {
    let case = Case::new("h2o_cas00", MrThresholds::default());
    let spaces = case.spaces(case.thresholds.ccsd.mp2.t_cut_pno);
    assert!(spaces.parts.is_empty() && spaces.delta_e_pno.is_empty());
    let orbitals = &case.casscf.orbitals;
    let like = transform_vv(orbitals, &case.pairs.domains);
    let thresholds = &case.thresholds.ccsd;
    let made = spaces.equations(orbitals, &case.pairs, &like, thresholds);
    let own = Equations::new(orbitals, &case.pairs, &like, thresholds).unwrap();
    let made = made.unwrap();
    assert_eq!(made.bases.single, own.bases.single);
    assert_eq!(made.bases.pair, own.bases.pair);
}

/// A curve's spaces held at their sizes: with some LMOs outside the region,
/// the sizes the cutoffs gave give those spaces again, and one less in each a
/// space within it.
#[test]
fn at_counts_of_its_own_the_spaces_are_the_same() {
    let thresholds = MrThresholds {
        t_cut_active: 1e-3,
        ..MrThresholds::default()
    };
    let case = Case::new("butene", thresholds);
    let orbitals = &case.casscf.orbitals;
    let spaces = case.spaces(thresholds.ccsd.mp2.t_cut_pno);
    let n_outside = orbitals.n_lmo() - case.first.region.len();
    assert!(n_outside > 0, "every LMO is in the region");
    let counts = spaces.counts();
    let at = |counts: &Counts| {
        Spaces::at_counts(orbitals, &case.pairs, &case.basis, &case.first, counts)
    };
    let again = at(&counts).unwrap();
    let virtuals = |x: &Spaces| -> Vec<Virtuals> {
        let parts = x.parts.iter().filter(|x| x.key.family().virtuals() > 0);
        let parts = parts.map(|x| x.virtuals.clone());
        parts.chain(x.singles.iter().cloned()).collect()
    };
    assert_eq!(virtuals(&spaces), virtuals(&again));
    assert_eq!(spaces.delta_e_pno, again.delta_e_pno);

    let fewer = counts.iter().map(|(key, n)| (key.clone(), n.max(&1) - 1));
    let fewer = at(&fewer.collect()).unwrap();
    for (less, space) in virtuals(&fewer).iter().zip(virtuals(&spaces)) {
        assert_eq!(less.len(), space.len().max(1) - 1);
        let s = less.overlap(&space, &orbitals.paos);
        assert!(outside(&s, less.len()) < WITHIN_BAR);
    }
    // The families of the region's LMOs alone are not enough.
    let of_parts = |i: usize| case.first.region.binary_search(&i).is_ok();
    let inside = counts
        .iter()
        .filter(|((_, lmos), _)| lmos.iter().all(|&i| of_parts(i)));
    let inside: Counts = inside.map(|(key, &n)| (key.clone(), n)).collect();
    assert!(at(&inside).is_err());
}

/// V(ij) has every orbital of PNO(ij) near a cutoff of zero. `Sijr`'s own
/// density, of a rank of at most four here, has 2 to 4 of the 39.
#[test]
fn near_zero_a_pairs_space_is_not_less_than_its_pnos() {
    let mut thresholds = MrThresholds::zero();
    thresholds.ccsd.mp2.t_cut_pno = 1e-14;
    let case = Case::new("ethylene_90", thresholds);
    let spaces = case.spaces(1e-14);
    for state in &case.pairs.states {
        let [i, j] = state.pair;
        let lmos = if i == j { vec![i] } else { vec![i, j] };
        let part = spaces.part(Family::Sijr, &lmos).unwrap();
        let (n, pnos) = (part.virtuals.len(), state.pno.pnos.len());
        assert!(n >= pnos, "V({i}, {j}) has {n} of the {pnos} PNOs");
        assert_eq!(n, case.golden.n_virtual);
    }
}
