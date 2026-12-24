//! The residual (#6325), at seeded random amplitudes and CI vector:
//!
//! - **in complete spaces** on `h2o_sym`, every LMO in the region, it is
//!   `reference/dense.py`'s, class by class;
//! - **in cut spaces** on `butene` at the defaults the active part is the one
//!   made with every space the region's own, the amplitudes embedded, and
//!   projected afterwards;
//! - with every LMO in the region, what `Sir` is given of the singles'
//!   residual beyond it is zero once the two sides' fits are the same;
//! - with some left out, no normal-ordered `Sir` sees the amplitudes outside;
//! - 1 and 4 threads give the same bits.

use std::collections::BTreeMap;

use fb_dlpno_ccsd::energy::{Amplitudes as ClosedShell, Equations};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ic_mr_ccsd::basis::{Basis, Family, Key, Metric, normal_order_shift};
use fb_dlpno_ic_mr_ccsd::execute::Sizes;
use fb_dlpno_ic_mr_ccsd::first_order::FirstOrder;
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, load, reference_dir};
use fb_dlpno_ic_mr_ccsd::plan::{Class, Plan, Space, committed};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::{Region, Regions};
use fb_dlpno_ic_mr_ccsd::residual::{Active, Amplitudes, Residual};
use fb_dlpno_ic_mr_ccsd::spaces::{Spaces, carried};
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;
use fb_io::npy::read_npy;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The residual against the dense one, of each class's norm.
const DENSE_BAR: f64 = 1e-9;
/// The active part against the complete one projected, of its norm.
const PROJECTED_BAR: f64 = 1e-11;
/// `ΔR_ia` where there is nothing beyond the region, hartree.
const BEYOND_BAR: f64 = 1e-10;
/// What the amplitudes outside may move of a normal-ordered `Sir`, hartree.
const OUTSIDE_BAR: f64 = 1e-11;

struct Case {
    golden: Reference,
    casscf: Casscf,
    plan: Plan,
    basis: Basis,
    pairs: Pairs,
    spaces: Spaces,
    equations: Equations,
    region: Region,
}

impl Case {
    fn new(name: &str, thresholds: &MrThresholds) -> Case {
        let golden = load(name).unwrap();
        let casscf = Casscf::new(&golden).unwrap();
        let plan = committed().unwrap();
        let basis = Metric::new(&plan, &casscf.space)
            .basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)
            .unwrap();
        let ccsd = &thresholds.ccsd;
        let regions = Regions::new(&casscf, &golden.molecule.molecule, &ccsd.mp2).unwrap();
        let first = FirstOrder::new(&plan, &regions, &basis, thresholds).unwrap();
        let region = regions.region(&first.region).unwrap();
        let orbitals = &casscf.orbitals;
        let pairs = classify(orbitals, ccsd).unwrap();
        let spaces = Spaces::new(orbitals, &pairs, &basis, &first, ccsd).unwrap();
        let like = transform_vv(orbitals, &pairs.domains);
        let equations = spaces.equations(orbitals, &pairs, &like, ccsd).unwrap();
        println!(
            "{name}: {} of {} LMOs in the region, {} of {} pairs strong",
            region.members.len(),
            golden.n_core,
            pairs.n_strong(),
            pairs.strong.len()
        );
        Case {
            golden,
            casscf,
            plan,
            basis,
            pairs,
            spaces,
            equations,
            region,
        }
    }

    fn residual(&self) -> Residual<'_> {
        let region = Some(&self.region);
        Residual::new(
            &self.plan,
            &self.casscf,
            &self.equations,
            &self.spaces,
            region,
        )
        .unwrap()
    }

    fn sizes(&self) -> Sizes {
        Sizes {
            core: self.region.members.len(),
            active: self.region.n_active,
            virtuals: self.region.virtuals.len(),
        }
    }

    /// The raw arrays of a key cut from whole ones over the region.
    fn cut(
        &self,
        whole: &BTreeMap<Class, Vec<f64>>,
        (family, lmos, virtuals): (Family, &[usize], &Virtuals),
    ) -> Vec<Vec<f64>> {
        let members = &self.region.members;
        let core: Vec<usize> = (0..family.cores())
            .map(|k| members.binary_search(&lmos[k % lmos.len()]).unwrap())
            .collect();
        let labels = family.virtuals();
        let out = match labels {
            0 => Vec::new(),
            _ => (self.region).carry_out(virtuals, &self.casscf.orbitals.paos),
        };
        let class = |&class: &Class| {
            let places = Key::places(class, &core, self.sizes());
            let part: Vec<f64> = places.iter().map(|&at| whole[&class][at]).collect();
            carried(labels, &out, self.region.virtuals.len(), &part)
        };
        family.classes().iter().map(class).collect()
    }

    /// The keys of the pairs within the region, and which pairs they are.
    fn inside(&self) -> Vec<(usize, Vec<usize>, &Virtuals)> {
        let bases = &self.equations.bases;
        let pairs = bases.pairs.iter().zip(&bases.pair).enumerate();
        let inside = |i: &usize| self.region.members.contains(i);
        pairs
            .filter(|(_, (pair, _))| pair.iter().all(inside))
            .map(|(p, (&[i, j], space))| (p, if i == j { vec![i] } else { vec![i, j] }, space))
            .collect()
    }

    /// The first-order amplitudes, a solve's start.
    fn first_order(&self) -> Amplitudes {
        let mut t = self.random(0, 0.0);
        for (p, t) in t.closed.t2.iter_mut().enumerate() {
            *t = self.pairs.amplitudes(&self.casscf.orbitals, p);
        }
        t.active = self
            .spaces
            .parts
            .iter()
            .map(|x| x.amplitudes.clone())
            .collect();
        t
    }

    /// Every amplitude uniform in ±`scale`, those named twice symmetric.
    fn random(&self, seed: u64, scale: f64) -> Amplitudes {
        let mut rng = XorShiftRng::seed_from_u64(seed);
        let mut uniform = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|_| scale * (2.0 * rng.random::<f64>() - 1.0))
                .collect()
        };
        let bases = &self.equations.bases;
        let of_part = |i: usize| self.spaces.part(Family::Sir, &[i]).is_some();
        let t1 = bases.single.iter().enumerate();
        let t1 = t1.map(|(i, x)| uniform(if of_part(i) { 0 } else { x.len() }));
        let t1 = t1.collect();
        let t2 = bases.pairs.iter().zip(&bases.pair).map(|(&[i, j], x)| {
            let n = x.len();
            let mut t = uniform(n * n);
            if i == j {
                let turned = transposed(&t, (n, n));
                add(&mut t, 1.0, &turned);
                t.iter_mut().for_each(|x| *x *= 0.5);
            }
            t
        });
        let t2 = t2.collect();
        let na = self.region.n_active;
        let mut part = |key: &Key| {
            let lengths = self.basis.elements(key);
            let mut t: Vec<Vec<f64>> = lengths.into_iter().map(&mut uniform).collect();
            // [r, s, t, u], or [t, u] of (i, j) and of (j, i).
            let n = key.virtuals();
            let [a, b, c] = match key.family() {
                Family::Srs => [n, na, na],
                Family::Sij => [na, t[0].len() / (na * na), 1],
                _ => return t,
            };
            let swapped = |at: usize| {
                let (p, q, rest) = (at % a, at / a % a, at / (a * a));
                let (t, u) = (rest % b, rest / b);
                let last = if c == 1 { b - 1 - t } else { u + b * t };
                q + a * (p + a * last)
            };
            t[0] = (0..t[0].len())
                .map(|at| 0.5 * (t[0][at] + t[0][swapped(at)]))
                .collect();
            t
        };
        let active = self.spaces.parts.iter().map(|x| part(&x.key)).collect();
        Amplitudes {
            closed: ClosedShell { t1, t2 },
            active,
        }
    }

    /// A normalised CI vector, `ci[α, β]` symmetric: not the reference's.
    fn random_ci(&self) -> Vec<f64> {
        let mut rng = XorShiftRng::seed_from_u64(6325);
        let (n, _) = self.casscf.space.shape();
        let x: Vec<f64> = (0..n * n).map(|_| rng.random::<f64>() - 0.5).collect();
        let mut ci = transposed(&x, (n, n));
        add(&mut ci, 1.0, &x);
        let norm = norm(&ci);
        ci.iter().map(|x| x / norm).collect()
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| x.abs().max(m))
}

/// A pair's raw residual of ccsd's, `4 R − 2 Rᵀ`.
fn raw_pair(r: &[f64]) -> Vec<f64> {
    let n = r.len().isqrt();
    let mut out: Vec<f64> = r.iter().map(|x| 4.0 * x).collect();
    add(&mut out, -2.0, &transposed(r, (n, n)));
    out
}

/// Misses by class: the squares of the differences, and of what is wanted.
#[derive(Default)]
struct Misses(BTreeMap<&'static str, [f64; 2]>);

impl Misses {
    fn add(&mut self, class: Class, made: &[f64], want: &[f64]) {
        assert_eq!(made.len(), want.len(), "{class:?}");
        let sums = self.0.entry(class.name()).or_default();
        for (made, want) in made.iter().zip(want) {
            sums[0] += (made - want).powi(2);
            sums[1] += want * want;
        }
    }

    /// Every class seen, each under `bar` of its norm.
    fn check(&self, what: &str, bar: f64) {
        assert_eq!(self.0.len(), Class::ALL.len(), "every class");
        for (class, sums) in &self.0 {
            let [miss, norm] = sums.map(f64::sqrt);
            println!("{what}, {class:5}: {:.1e} of {norm:.2e}", miss / norm);
        }
        for (class, [miss, norm]) in &self.0 {
            let miss = (miss / norm).sqrt();
            assert!(miss < bar, "{what}, {class}: {miss:e}");
        }
    }
}

/// `t` with the class's axes over `turn`'s columns, one matrix a space.
fn turned(t: Vec<f64>, class: Class, sizes: Sizes, turn: &dyn Fn(Space) -> Vec<f64>) -> Vec<f64> {
    class.axes().into_iter().fold(t, |mut t, axis| {
        let n = axis.map_or(2, |x| sizes.of(x));
        let rest = t.len() / n;
        // (p, rest) → (rest, p'), so every axis once is all in order.
        if let Some(space) = axis {
            t = matmul(&turn(space), (n, n), true, &t, (n, rest), false);
        }
        transposed(&t, (n, rest))
    })
}

#[test]
fn in_complete_spaces_it_is_the_dense_one() {
    let case = Case::new("h2o_sym", &MrThresholds::zero());
    let (golden, region) = (&case.golden, &case.region);
    let folder = reference_dir().join("h2o_sym").join("random");
    let read = |name: &str| read_npy(&folder.join(format!("{name}.npy"))).unwrap().data;
    // The golden's canonical orbitals by the region's.
    let nao = golden.nao;
    let s = &case.casscf.orbitals.reference.s;
    let turn = |space: Space| {
        let from = match space {
            Space::Core => golden.core(),
            Space::Active => golden.active(),
            Space::Virtual => golden.virtuals(),
        };
        let to = region.range(space);
        let to = &region.coefficients[nao * to.start..nao * to.end];
        let n = from.len() / nao;
        let half = matmul(s, (nao, nao), false, to, (nao, n), false);
        matmul(from, (nao, n), true, &half, (nao, n), false)
    };
    let whole = |what: &str| -> BTreeMap<Class, Vec<f64>> {
        let class = |class: Class| {
            let array = read(&format!("{what}_{}", class.name()));
            (class, turned(array, class, case.sizes(), &turn))
        };
        Class::ALL.map(class).into()
    };
    let (t, want) = (whole("t"), whole("r"));

    let part = |x| case.cut(&t, x);
    let parts = &case.spaces.parts;
    let key = |k: usize| {
        (
            parts[k].key.family(),
            &parts[k].lmos[..],
            &parts[k].virtuals,
        )
    };
    let pairs = case.inside();
    let amplitudes = Amplitudes {
        closed: ClosedShell {
            t1: vec![Vec::new(); golden.n_core],
            t2: (pairs.iter())
                .map(|(_, lmos, space)| {
                    let half = &part((Family::Sijrs, lmos, space))[0];
                    let one = &half[..space.len().pow(2)];
                    one.iter().map(|x| 2.0 * x).collect()
                })
                .collect(),
        },
        active: (0..parts.len()).map(|k| part(key(k))).collect(),
    };
    let residual = case.residual();
    let gathered = residual.gather(&amplitudes);
    for (class, t) in &t {
        let mut off = gathered.region[class].clone();
        add(&mut off, -1.0, t);
        let off = largest(&off);
        assert!(off < 1e-13, "{class:?} gathered: {off:e}");
    }
    let point = residual.point(&read("ci")).unwrap();
    let made = residual.at(&point, &gathered).unwrap();

    let mut misses = Misses::default();
    for (k, made) in made.active.iter().enumerate() {
        let classes = key(k).0.classes().iter();
        for ((&class, made), want) in classes.zip(made).zip(case.cut(&want, key(k))) {
            misses.add(class, made, &want);
        }
    }
    for (p, lmos, space) in &pairs {
        let want = &case.cut(&want, (Family::Sijrs, lmos, space))[0];
        let made = raw_pair(&made.closed.t2[*p]);
        misses.add(Class::Sijrs, &made, &want[..made.len()]);
    }
    misses.check("h2o_sym against the dense residual", DENSE_BAR);
}

/// No complete basis sees an amplitude taken in another key's space.
#[test]
fn the_cut_active_part_is_the_complete_one_projected() {
    let case = Case::new("butene", &MrThresholds::default());
    let (region, paos) = (&case.region, &case.casscf.orbitals.paos);
    let ci = case.random_ci();
    let residual = case.residual();
    let t = case.random(1, 0.1);
    let gathered = residual.gather(&t);
    let point = residual.point(&ci).unwrap();
    let clock = std::time::Instant::now();
    let made = residual.at(&point, &gathered).unwrap();
    println!("butene: one residual {:.2?}", clock.elapsed());

    // The same amplitudes, and every space the region's.
    let pairs = case.inside();
    let of_pairs = pairs.iter().map(|(p, lmos, space)| {
        let t: Vec<f64> = t.closed.t2[*p].iter().map(|x| 0.5 * x).collect();
        let n = space.len();
        let both = match lmos.len() {
            1 => t,
            _ => [&t[..], &transposed(&t, (n, n))].concat(),
        };
        (Family::Sijrs, &lmos[..], *space, vec![both])
    });
    let of_parts = case.spaces.parts.iter().zip(&t.active);
    let of_parts = of_parts.map(|(x, t)| (x.key.family(), &x.lmos[..], &x.virtuals, t.clone()));
    let keys: Vec<_> = of_pairs.chain(of_parts).collect();
    let embedded: Vec<Vec<Vec<f64>>> = keys
        .iter()
        .map(|(family, _, space, t)| {
            let into = region.carry_in(space, paos);
            let t = t.iter();
            t.map(|t| carried(family.virtuals(), &into, space.len(), t))
                .collect()
        })
        .collect();
    // At no bytes for a whole program, so by the one under a cap.
    let complete: Vec<_> = keys.iter().map(|x| (x.0, x.1, &region.virtuals)).collect();
    let active = Active::new(&case.plan, &case.casscf, region, &complete, 0).unwrap();
    let fixed = active.fix(&case.casscf.space.rdms(&ci)).unwrap();
    let whole = active.at(&fixed, &active.gather(&embedded)).unwrap();
    let projected: Vec<Vec<Vec<f64>>> = keys
        .iter()
        .zip(whole)
        .map(|((family, _, space, _), r)| {
            let out = region.carry_out(space, paos);
            let r = r.iter();
            r.map(|r| carried(family.virtuals(), &out, region.virtuals.len(), r))
                .collect()
        })
        .collect();

    // The closed-shell part and `Sir`'s share of it taken off.
    let closed = case.equations.residual(&gathered.closed);
    let beyond = residual.singles_beyond(&gathered, &closed).unwrap();
    let gamma = &case.casscf.space.rdms(&ci)[0];
    let shift = normal_order_shift(Class::Sir, gamma, region.n_active).unwrap();
    let (wanted_pairs, wanted_parts) = projected.split_at(pairs.len());
    let mut misses = Misses::default();
    for ((p, ..), want) in pairs.iter().zip(wanted_pairs) {
        let mut made = raw_pair(&made.closed.t2[*p]);
        add(&mut made, -1.0, &raw_pair(&closed.t2[*p]));
        misses.add(Class::Sijrs, &made, &want[0][..made.len()]);
    }
    let mut every_beyond = beyond.iter();
    let parts = case.spaces.parts.iter().zip(&made.active);
    for ((part, made), want) in parts.zip(wanted_parts) {
        let mut made = made.clone();
        if part.key.family() == Family::Sir {
            add(&mut made[0], -2.0, &closed.t1[part.lmos[0]]);
            let beyond = every_beyond.next().unwrap();
            for (r, g) in made[1].chunks_exact_mut(beyond.len()).zip(&shift) {
                add(r, *g, beyond);
            }
        }
        let classes = part.key.family().classes().iter();
        for ((&class, made), want) in classes.zip(&made).zip(want) {
            misses.add(class, made, want);
        }
    }
    misses.check("butene against the projected residual", PROJECTED_BAR);
    let sizes: Vec<usize> = keys.iter().map(|x| x.2.len()).collect();
    assert!(sizes.iter().any(|&n| n < region.virtuals.len()), "cut");
    println!(
        "ΔR_ia at random amplitudes {:.1e}",
        largest(&beyond.concat())
    );
    let start = residual.gather(&case.first_order());
    let closed = case.equations.residual(&start.closed);
    let beyond = residual.singles_beyond(&start, &closed).unwrap();
    let singles = largest(&closed.t1.concat());
    println!(
        "ΔR_ia at the first-order ones {:.1e}, R_ia {:.1e}",
        largest(&beyond.concat()),
        2.0 * singles
    );
}

/// `ΔR_ia` is then what the closed-shell part cuts, its fitting domains and the
/// natural orbitals, and zero without them.
#[test]
fn with_every_lmo_in_the_region_nothing_is_beyond_it() {
    for name in ["h2o_sym", "ethylene_90", "butene"] {
        let case = Case::new(name, &MrThresholds::zero());
        let residual = case.residual();
        let gathered = residual.gather(&case.random(2, 0.1));
        let closed = case.equations.residual(&gathered.closed);
        let beyond = residual.singles_beyond(&gathered, &closed).unwrap();
        assert_eq!(beyond.len(), case.golden.n_core);
        let (off, of) = (largest(&beyond.concat()), largest(&closed.t1.concat()));
        println!("{name}: ΔR_ia {off:.1e} hartree, R_ia {:.1e}", 2.0 * of);
        assert!(off < BEYOND_BAR, "{name}: {off:e}");
    }
}

/// With LMOs left out: `Sir`'s functions are normal-ordered, so off `ia`, and
/// what the amplitudes outside do to the singles may not reach them. The plain
/// `Sir`'s residual has it, by `γ_tu` and `−½ γ_tu`.
#[test]
fn no_normal_ordered_double_sees_the_singles_outside() {
    let thresholds = MrThresholds {
        t_cut_active: 6e-4,
        ..MrThresholds::default()
    };
    let case = Case::new("butene", &thresholds);
    let members = &case.region.members;
    assert!(members.len() < case.golden.n_core);
    let residual = case.residual();
    let point = residual.point(&case.casscf.ci).unwrap();
    let inside = case.random(3, 0.05);
    // Other amplitudes outside, the same within.
    let mut other = inside.clone();
    let fresh = case.random(4, 0.05);
    other.closed.t1 = fresh.closed.t1;
    for (p, pair) in case.equations.bases.pairs.iter().enumerate() {
        if !pair.iter().all(|i| members.contains(i)) {
            other.closed.t2[p].clone_from(&fresh.closed.t2[p]);
        }
    }
    let at = |t: &Amplitudes| residual.at(&point, &residual.gather(t)).unwrap();
    let (r, s) = (at(&inside), at(&other));
    let (x, y) = (
        residual.orthogonal(&case.basis, &r),
        residual.orthogonal(&case.basis, &s),
    );
    let (mut single, mut double, mut plain) = (0.0f64, 0.0f64, 0.0f64);
    for (k, part) in case.spaces.parts.iter().enumerate() {
        let squares: Vec<f64> = (x[k].iter().zip(&y[k]))
            .map(|(x, y)| (x - y).powi(2))
            .collect();
        if part.key.family() == Family::Sir {
            let moved = case.basis.sums(&part.key, &squares);
            single = single.max(moved[0].sqrt());
            double = double.max(moved[1].sqrt());
            let off = r.active[k][1].iter().zip(&s.active[k][1]);
            plain = off.fold(plain, |m, (r, s)| m.max((r - s).abs()));
        } else {
            assert_eq!(
                largest(&squares),
                0.0,
                "{:?} sees the region alone",
                part.key
            );
        }
    }
    println!(
        "{} LMOs of {}: ia moves by {single:.1e}, the plain Sir by {plain:.1e}, \
         the normal-ordered by {double:.1e}",
        members.len(),
        case.golden.n_core
    );
    assert!(single > 1e-3 && plain > 1e-3);
    assert!(double < OUTSIDE_BAR, "{double:e}");

    // The same bits at any number of threads.
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(|| {
            let residual = case.residual();
            let point = residual.point(&case.casscf.ci).unwrap();
            let r = residual.at(&point, &residual.gather(&inside)).unwrap();
            (r.closed.t1, r.closed.t2, r.active)
        })
    };
    assert_eq!(run(1), run(4));
}
#[test]
fn without_active_orbitals_it_is_the_closed_shell_one() {
    let thresholds = MrThresholds::default().ccsd;
    let casscf = Casscf::new(&load("h2o_cas00").unwrap()).unwrap();
    let orbitals = &casscf.orbitals;
    let pairs = classify(orbitals, &thresholds).unwrap();
    let like = transform_vv(orbitals, &pairs.domains);
    let equations = Equations::new(orbitals, &pairs, &like, &thresholds).unwrap();
    let spaces = Spaces {
        parts: Vec::new(),
        delta_e_pno: BTreeMap::new(),
        singles: equations.bases.single.clone(),
    };
    let plan = committed().unwrap();
    let residual = Residual::new(&plan, &casscf, &equations, &spaces, None).unwrap();
    let single = equations.bases.single.iter();
    let t = ClosedShell {
        t1: single.map(|x| vec![0.01; x.len()]).collect(),
        t2: (0..pairs.states.len())
            .map(|p| pairs.amplitudes(orbitals, p))
            .collect(),
    };
    let own = equations.residual(&t);
    let gathered = residual.gather(&Amplitudes {
        closed: t,
        active: Vec::new(),
    });
    assert!(gathered.region.is_empty());
    let point = residual.point(&casscf.ci).unwrap();
    let made = residual.at(&point, &gathered).unwrap();
    assert!(made.active.is_empty());
    assert_eq!((made.closed.t1, made.closed.t2), (own.t1, own.t2));
}
