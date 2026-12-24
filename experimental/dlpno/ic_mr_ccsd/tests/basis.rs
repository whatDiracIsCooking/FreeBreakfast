//! `basis` against `reference/active.py`'s arrays: `metric.py`'s metric and
//! its orthogonal operators at η = 1e-4, the doubles normal-ordered and the
//! cut absolute, and `solve.py`'s denominators, for the seeded random singlets
//! of `active`, the CI vectors of `h2o_sym` and `h2o_str`, and `cas44_weak`,
//! the one that loses singles to the cut. X itself is free
//! within a degenerate eigenvalue, so X Xᵀ and X d Xᵀ are what is compared.

use std::io::Read;

use fb_dlpno_ccsd::linalg::{eigh, matmul};
use fb_dlpno_ic_mr_ccsd::active::ActiveSpace;
use fb_dlpno_ic_mr_ccsd::basis::{Basis, Family, Key, Metric, normal_order_shift};
use fb_dlpno_ic_mr_ccsd::goldens::{load, reference_dir};
use fb_dlpno_ic_mr_ccsd::plan::{Class, Space, committed};
use fb_io::npy::{parse_npy, read_npy};
use flate2::read::GzDecoder;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

const ETA: f64 = 1e-4;
const RAW_BAR: f64 = 1e-12;
const PROJECTOR_BAR: f64 = 1e-9;
const DENOMINATOR_BAR: f64 = 1e-9;
const UNIT_BAR: f64 = 1e-10;
/// X d Xᵀ is compared where no two eigenvalues of a block are closer, over
/// the larger one.
const APART: f64 = 5e-6;
/// Name, active orbitals, electrons of each spin.
const CASES: [(&str, usize, usize); 6] = [
    ("cas22", 2, 1),
    ("cas44", 4, 2),
    ("cas64", 4, 3),
    ("cas44_weak", 4, 2),
    ("h2o_sym", 4, 2),
    ("h2o_str", 4, 2),
];

struct Case {
    name: &'static str,
    n: usize,
    metric: Metric,
    ci: Vec<f64>,
    gamma: Vec<f64>,
    /// F over two core, the active and two virtual orbitals.
    fock: Vec<Vec<f64>>,
    header: Value,
}

impl Case {
    fn new((name, n, spin): (&'static str, usize, usize)) -> Self {
        let ci = if name == "cas44_weak" {
            let path = reference_dir().join("basis/cas44_weak_ci.npy");
            read_npy(&path).unwrap().data
        } else if name.starts_with("cas") {
            let path = reference_dir().join("active").join(name).join("ci.npy");
            read_npy(&path).unwrap().data
        } else {
            load(name).unwrap().ci
        };
        let text = std::fs::read_to_string(reference_dir().join("basis/basis.json")).unwrap();
        let header = serde_json::from_str::<Value>(&text).unwrap()[name].clone();
        let space = ActiveSpace::new(n, (spin, spin)).unwrap();
        let row = |x: &Value| {
            let x = x.as_array().unwrap().iter();
            x.map(|x| x.as_f64().unwrap()).collect()
        };
        Self {
            name,
            n,
            metric: Metric::new(&committed().unwrap(), &space),
            gamma: space.rdms(&ci)[0].clone(),
            ci,
            fock: header["fock"].as_array().unwrap().iter().map(row).collect(),
            header,
        }
    }

    fn basis(&self) -> Basis {
        let active = 2..2 + self.n;
        let fock: Vec<f64> = active
            .clone()
            .flat_map(|q| active.clone().map(move |p| (p, q)))
            .map(|(p, q)| self.fock[p][q])
            .collect();
        self.metric.basis(&self.ci, &fock, ETA).unwrap()
    }

    fn denominators(&self, basis: &Basis, key: &Key, core: &[usize]) -> Vec<f64> {
        let core: Vec<f64> = core.iter().map(|&i| self.fock[i][i]).collect();
        let first = 2 + self.n;
        let virtuals: Vec<f64> = (first..first + key.virtuals())
            .map(|r| self.fock[r][r])
            .collect();
        basis.denominators(key, &core, &virtuals)
    }

    fn length(&self, axis: Option<Space>) -> usize {
        if axis == Some(Space::Active) {
            self.n
        } else {
            2
        }
    }

    fn elements(&self, class: Class) -> usize {
        class.axes().into_iter().map(|x| self.length(x)).product()
    }

    /// The committed blocks of a matrix over two core and two virtual
    /// orbitals.
    fn golden(&self, what: &str) -> Vec<(Class, Class, Vec<f64>)> {
        let path = reference_dir().join(format!("basis/{}_{what}.npy.gz", self.name));
        let mut bytes = Vec::new();
        GzDecoder::new(std::fs::File::open(path).unwrap())
            .read_to_end(&mut bytes)
            .unwrap();
        let mut rest = &parse_npy(&bytes).unwrap().data[..];
        let out = pairs()
            .map(|(bra, ket)| {
                let (part, left) = rest.split_at(self.elements(bra) * self.elements(ket));
                rest = left;
                (bra, ket, part.to_vec())
            })
            .collect();
        assert!(rest.is_empty());
        out
    }

    /// Where each element of a key's array of `class` stands in the class's
    /// own, both by the documented axes.
    fn places(&self, class: Class, core: &[usize]) -> Vec<usize> {
        let axes = class.axes();
        let orders: &[[usize; 2]] = match core {
            [i, j] if i != j => &[[0, 1], [1, 0]],
            _ => &[[0, 1]],
        };
        let mut out = Vec::new();
        for order in orders {
            let (mut places, mut stride, mut label) = (vec![0], 1, 0);
            for axis in &axes {
                let length = self.length(*axis);
                let along = if *axis == Some(Space::Core) {
                    let i = core[order[label]];
                    label += 1;
                    i..i + 1
                } else {
                    0..length
                };
                places = along
                    .flat_map(|x| places.iter().map(move |p| p + x * stride))
                    .collect();
                stride *= length;
            }
            out.extend(places);
        }
        out
    }

    /// The committed matrix over all of a key's operators, both ways round.
    fn joined(
        &self,
        golden: &[(Class, Class, Vec<f64>)],
        family: Family,
        core: &[usize],
    ) -> Vec<f64> {
        let places: Vec<(Class, usize)> = family
            .classes()
            .iter()
            .flat_map(|&x| self.places(x, core).into_iter().map(move |p| (x, p)))
            .collect();
        let mut out = Vec::new();
        for &(ket, q) in &places {
            for &(bra, p) in &places {
                let find = |x: Class, y: Class| golden.iter().find(|g| (g.0, g.1) == (x, y));
                out.push(match find(bra, ket) {
                    Some((.., block)) => block[p + self.elements(bra) * q],
                    None => find(ket, bra).unwrap().2[q + self.elements(ket) * p],
                });
            }
        }
        out
    }
}

/// The matrix of a map of a key's arrays, column by column.
fn matrix(elements: &[usize], map: impl Fn(&[Vec<f64>]) -> Vec<Vec<f64>>) -> Vec<f64> {
    let mut out = Vec::new();
    for (k, &columns) in elements.iter().enumerate() {
        for column in 0..columns {
            let mut one: Vec<Vec<f64>> = elements.iter().map(|&n| vec![0.0; n]).collect();
            one[k][column] = 1.0;
            out.extend(map(&one).concat());
        }
    }
    out
}

/// `metric.PAIRS`.
fn pairs() -> impl Iterator<Item = (Class, Class)> {
    let coupled = [Family::Sir, Family::Si, Family::Sr].map(|x| (x.classes()[0], x.classes()[1]));
    Class::ALL.into_iter().map(|x| (x, x)).chain(coupled)
}

/// Every key over `cores` LMOs, each with `virtuals` virtual orbitals.
fn keys(cores: usize, virtuals: usize) -> Vec<(Family, Vec<usize>, Key)> {
    let mut out = Vec::new();
    for family in Family::ALL {
        let labels: Vec<Vec<usize>> = match family.cores() {
            0 => vec![vec![]],
            1 => (0..cores).map(|i| vec![i]).collect(),
            _ => (0..cores)
                .flat_map(|i| (i..cores).map(move |j| vec![i, j]))
                .collect(),
        };
        let virtuals = virtuals * usize::from(family.virtuals() > 0);
        for core in labels {
            let key = Key::new(family, &core, virtuals);
            out.push((family, core, key));
        }
    }
    out
}

fn unit(n: usize, k: usize) -> Vec<f64> {
    (0..n).map(|x| f64::from(u8::from(x == k))).collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| f64::max(m, x.abs()))
}

fn miss(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let each = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    each.fold(0.0, f64::max)
}

#[test]
fn the_raw_metric() {
    for case in CASES.map(Case::new) {
        let raw = case.metric.raw(&case.ci).unwrap();
        let mut worst = 0.0;
        for (bra, ket, want) in case.golden("s") {
            let made = &raw[&format!("{},{}", bra.name(), ket.name())];
            worst = f64::max(worst, miss(made, &want));
        }
        println!("{}: {worst:.1e}", case.name);
        assert!(worst <= RAW_BAR);
        assert_eq!(raw.len(), pairs().count());
    }
}

/// S, X Xᵀ and X d Xᵀ of every key, column by column through the public maps.
///
/// X Xᵀ is the inverse of S over what is kept, so a miss of δ in S is one of
/// δ/λ² in it, λ the least kept eigenvalue (4.6e-4 for `h2o_sym`): it and X d
/// Xᵀ are held relative to the key's largest element, and the projector X Xᵀ S,
/// where δ/λ stays, to the same bar as it stands.
#[test]
fn the_maps() {
    for case in CASES.map(Case::new) {
        let basis = case.basis();
        let [s, xx, xdx] = ["s", "xx", "xdx"].map(|x| case.golden(x));
        let gap = |class: &Class| case.header["gaps"][class.name()].as_f64().unwrap();
        // S, X Xᵀ S, and X Xᵀ and X d Xᵀ, each as it stands and relative.
        let mut worst = [0.0_f64; 6];
        for (family, core, key) in keys(2, 2) {
            let elements = basis.elements(&key);
            let d = case.denominators(&basis, &key, &core);
            let golden = [&s, &xx, &xdx].map(|x| case.joined(x, family, &core));
            let made = [
                matrix(&elements, |t| basis.overlaps(&key, t)),
                matrix(&elements, |r| {
                    basis.to_raw(&key, &basis.to_orthogonal(&key, r))
                }),
                matrix(&elements, |r| {
                    let t = basis.to_orthogonal(&key, r);
                    let t: Vec<f64> = t.iter().zip(&d).map(|(t, d)| t * d).collect();
                    basis.to_raw(&key, &t)
                }),
            ];
            let n: usize = elements.iter().sum();
            let projector = |x: &[Vec<f64>; 3]| matmul(&x[1], (n, n), false, &x[0], (n, n), false);
            let mut now = [
                miss(&made[0], &golden[0]),
                miss(&projector(&made), &projector(&golden)),
                miss(&made[1], &golden[1]),
                0.0,
                0.0,
                0.0,
            ];
            now[3] = now[2] / largest(&golden[1]).max(1.0);
            if family.classes().iter().all(|x| gap(x) > APART) {
                now[4] = miss(&made[2], &golden[2]);
                now[5] = now[4] / largest(&golden[2]).max(1.0);
            }
            for (worst, now) in worst.iter_mut().zip(now) {
                *worst = worst.max(now);
            }
        }
        let close = |x: &Class| gap(x) <= APART;
        let skipped: Vec<Class> = Class::ALL.into_iter().filter(close).collect();
        let [s, projector, xx, relative_xx, xdx, relative_xdx] = worst;
        println!(
            "{}: S {s:.1e}, X Xᵀ S {projector:.1e}, X Xᵀ {xx:.1e}, relative {relative_xx:.1e}, \
             X d Xᵀ {xdx:.1e}, relative {relative_xdx:.1e} without {skipped:?}",
            case.name
        );
        assert!(s <= RAW_BAR);
        assert!(projector <= PROJECTOR_BAR);
        assert!(relative_xx <= PROJECTOR_BAR);
        assert!(relative_xdx <= DENOMINATOR_BAR);
        // One random vector has close eigenvalues; its sums are held below.
        assert_eq!(skipped.is_empty(), case.name != "cas64");
    }
}

#[test]
fn the_sums_of_the_denominators() {
    for case in CASES.map(Case::new) {
        let basis = case.basis();
        let mut sums = [0.0; Class::ALL.len()];
        for (family, core, key) in keys(2, 2) {
            let d = case.denominators(&basis, &key, &core);
            for (k, d) in d.iter().enumerate() {
                // A kept single has no double in it, a double has.
                let t = basis.to_raw(&key, &unit(basis.len(&key), k));
                let at = t.iter().rposition(|x| largest(x) > 0.0).unwrap();
                sums[family.classes()[at] as usize] += d;
            }
        }
        let mut worst = 0.0;
        for (class, sum) in Class::ALL.into_iter().zip(sums) {
            let want = case.header["sums"][class.name()].as_f64().unwrap();
            worst = f64::max(worst, (sum - want).abs());
        }
        println!("{}: {worst:.1e}", case.name);
        assert!(worst <= DENOMINATOR_BAR);
    }
}

/// Over three LMOs and five virtual orbitals.
#[test]
fn the_kept_counts() {
    for case in CASES.map(Case::new) {
        let keys: Vec<Key> = keys(3, 5).into_iter().map(|x| x.2).collect();
        let kept = case.basis().kept(&keys);
        let mut worst = 0.0;
        for class in Class::ALL {
            let (kept, want) = (kept[&class], &case.header["edges"][class.name()]);
            let count = case.header["kept"][class.name()].as_u64().unwrap();
            assert_eq!(kept.count as u64, count, "{} {}", case.name, class.name());
            for (made, want) in [kept.below, kept.above]
                .into_iter()
                .zip([&want[0], &want[1]])
            {
                assert_eq!(made.is_some(), want.is_f64(), "{} {want}", class.name());
                let both = made.zip(want.as_f64());
                worst = f64::max(worst, both.map_or(0.0, |(x, y)| (x - y).abs()));
            }
        }
        println!("{}: next to the cut {worst:.1e}", case.name);
        assert!(worst <= RAW_BAR);
    }
}

/// `Xᵀ S X = 1`, and X Xᵀ commutes with a rotation of the key's virtual
/// orbitals: S's blocks at `r = s` and at `r ≠ s` fit together, and so do
/// their cuts.
#[test]
fn any_number_of_virtual_orbitals() {
    let mut rng = XorShiftRng::seed_from_u64(6318);
    for case in [CASES[0], CASES[1], CASES[3], CASES[4]].map(Case::new) {
        let basis = case.basis();
        for n in [1, 2, 7] {
            let half: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
            let u = eigh(&matmul(&half, (n, n), true, &half, (n, n), false), n)
                .unwrap()
                .1;
            let mut worst = [0.0_f64; 2];
            for (family, _, key) in keys(2, n) {
                let size = basis.len(&key);
                assert_eq!(size > 0, basis.kept([&key]).values().any(|x| x.count > 0));
                for k in 0..size {
                    let one = unit(size, k);
                    let back = basis.project(&key, &basis.to_raw(&key, &one));
                    worst[0] = worst[0].max(miss(&back, &one));
                }
                // The virtual axes are the fastest.
                let turned = |arrays: &[Vec<f64>]| -> Vec<Vec<f64>> {
                    let turn = |x: &Vec<f64>| {
                        let mut x = x.clone();
                        for _ in 0..family.virtuals() {
                            // [r, …] to […, r], turned.
                            x = matmul(&x, (n, x.len() / n), true, &u, (n, n), false);
                        }
                        let rest = x.len() / n.pow(family.virtuals() as u32);
                        fb_dlpno_ccsd::linalg::transposed(&x, (rest, x.len() / rest.max(1)))
                    };
                    arrays.iter().map(turn).collect()
                };
                let r: Vec<Vec<f64>> = basis
                    .elements(&key)
                    .iter()
                    .map(|&n| (0..n).map(|_| rng.random_range(-1.0..1.0)).collect())
                    .collect();
                let onto = |r: &[Vec<f64>]| basis.to_raw(&key, &basis.to_orthogonal(&key, r));
                for (a, b) in onto(&turned(&r)).iter().zip(turned(&onto(&r))) {
                    let scale = largest(&b).max(1.0);
                    worst[1] = worst[1].max(miss(a, &b) / scale);
                }
            }
            println!(
                "{}, {n} virtuals: Xᵀ S X {:.1e}, turned {:.1e}",
                case.name, worst[0], worst[1]
            );
            assert!(worst[0] <= UNIT_BAR);
            assert!(worst[1] <= PROJECTOR_BAR);
        }
    }
}

/// `Sir`'s operators hold `ia`'s as [`normal_order_shift`] says, which is
/// what a singles residual made elsewhere adds to `Sir`'s.
#[test]
fn the_singles_in_sir() {
    let case = Case::new(CASES[1]);
    let basis = case.basis();
    let shift = normal_order_shift(Class::Sir, &case.gamma, case.n).unwrap();
    let key = Key::new(Family::Sir, &[0], 1);
    let of = basis.overlaps(&key, &[vec![1.0], vec![0.0; shift.len()]]);
    let want: Vec<f64> = shift.iter().map(|g| -g * of[0][0]).collect();
    assert!(miss(&of[1], &want) <= RAW_BAR);
    assert!((of[1][2] - 2.0 * case.gamma[1]).abs() <= RAW_BAR);
    assert!((of[1][3] + case.gamma[1]).abs() <= RAW_BAR);
    assert!(normal_order_shift(Class::Srs, &case.gamma, case.n).is_none());
}

#[test]
fn no_active_orbital() {
    let space = ActiveSpace::new(0, (0, 0)).unwrap();
    let basis = Metric::new(&committed().unwrap(), &space)
        .basis(&[1.0], &[], ETA)
        .unwrap();
    for (family, core, key) in keys(2, 3) {
        let kept = basis.kept([&key]);
        let count = |class| kept.get(&class).map_or(0, |x| x.count);
        let want = match (family, &core[..]) {
            (Family::Sir, _) => 3,
            // Half of an (i, j) pair's 18, all at (i, i) but the antisymmetric.
            (Family::Sijrs, [i, j]) => {
                if i == j {
                    6
                } else {
                    9
                }
            }
            _ => 0,
        };
        assert_eq!(basis.len(&key), want, "{family:?} {core:?}");
        assert_eq!(count(Class::Ia) + count(Class::Sijrs), want);
        let energies = vec![2.0; key.virtuals()];
        let d = basis.denominators(&key, &vec![-1.0; core.len()], &energies);
        let external = 3.0 * family.cores() as f64;
        assert!(d.iter().all(|d| (d - external).abs() <= UNIT_BAR));
    }
}
