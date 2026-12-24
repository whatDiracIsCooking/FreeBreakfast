//! `fb_relativistic::x2c_amfi` (#5640) against `reference/x2c_amfi.py`:
//!
//! - **The block, the same definition in numpy** (PySCF's atomic `X` and
//!   `R`, libcint's `int2e_p1vxp1`): O, S and Br in contracted cc-pVDZ at
//!   a seeded random symmetric D and at the baked SAD stamp, I in
//!   contracted x2c-SVPall and Au and Tl in contracted x2c-SVPall-2c
//!   (#6168) at a random D; within 1e-8 of the reference's largest element,
//!   `x2c_soc`'s bar (the atomic eigenproblem's conditioning). Each block's
//!   time is printed; I's, Au's and Tl's are bounded at 2 minutes.
//! - **The block's symmetry**: at the atomic density of Au and Tl
//!   (`fb_stamps::sad_density`), spherical, each pair of shells of one l
//!   is one radial number times the three angular momentum matrices, and
//!   every other pair zero; 1e-12 of the largest element.
//! - **The nonrelativistic limit**: at `c × 100`, each block equals
//!   `amfi::block` within 1e-3 of its largest element and within the
//!   picture change's leading term, `max_μ T_μμ / c²` of the atom's
//!   uncontracted set at that c (#5460's bar).
//! - **Thioformaldehyde's `H^SO`**: the AO triple of [`operator`], the
//!   8 × 8 `H^SO` through `soc::matrix` in `spin_states`' CASCI(4,3)
//!   states and every SOC_IJ against the generator's same contraction,
//!   1e-8 of the reference's largest; SOC(S₀, T₁) printed.
//!
//! The blocks are built one at a time (`SERIAL`), so each printed time is
//! one block's.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use fb_integrals_host::t_kinetic::kinetic;
use fb_relativistic::amfi;
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::soc::{active, c64, matrix, norms};
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use fb_relativistic::x2c_amfi::{block, operator};
use serde_json::Value;

const ATOMS: [(&str, BasisName); 4] = [
    ("o", BasisName::CcPvdz),
    ("s", BasisName::CcPvdz),
    ("br", BasisName::CcPvdz),
    ("i", BasisName::X2cSvpAll),
];
/// The first 6th-row atoms (#6168): N = 235 and 233 primitives.
const HEAVY: [(&str, BasisName); 2] = [
    ("au", BasisName::X2cSvpAll2c),
    ("tl", BasisName::X2cSvpAll2c),
];
/// The atoms with a baked SAD stamp in their set.
const WITH_STAMP: [&str; 3] = ["o", "s", "br"];
const AXES: [&str; 3] = ["x", "y", "z"];
const BLOCK_BAR: f64 = 1e-8;
const LIMIT_BAR: f64 = 1e-3;
const SOC_BAR: f64 = 1e-8;
const SPHERICAL_BAR: f64 = 1e-12;
/// One block of I, Au or Tl in debug, seconds.
const BLOCK_SECONDS: f64 = 120.0;
const NCAS: usize = 3;
/// Hartree to cm⁻¹ (CODATA 2018, PySCF's `HARTREE2WAVENUMBER`).
const HARTREE_TO_CM: f64 = 219_474.631_370_2;

static SERIAL: Mutex<()> = Mutex::new(());

/// Held while a block is built.
fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `max_k max |got^k − want^k| / max_k max |want^k|`.
fn relative_error(got: &[Vec<f64>; 3], want: &[Vec<f64>; 3]) -> f64 {
    let worst = largest(
        got.iter()
            .zip(want)
            .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| a - b)),
    );
    worst / largest(want.iter().flatten().copied())
}

/// One atom: its Z, its contracted shells, `n`, and its case stem.
struct AtomCase {
    z: i32,
    stamp: fb_basis::BasisStamp,
    test: molecules::TestMolecule,
    n: usize,
    stem: String,
}

impl AtomCase {
    fn load(name: &str, set: BasisName) -> Self {
        let test = molecules::load(name).unwrap();
        let z = i32::from(test.molecule.atoms()[0].element.z());
        let stamp = set.stamp().unwrap();
        let n = test
            .basis_in(set, Contraction::Contracted)
            .unwrap()
            .nao_sphe() as usize;
        let stem = test.case(set, Contraction::Contracted);
        Self {
            z,
            stamp,
            test,
            n,
            stem,
        }
    }

    /// The densities the generator wrote blocks at, by label.
    fn densities(&self, name: &str) -> Vec<(&'static str, Vec<f64>)> {
        let mut out = vec![(
            "random",
            molecules::read_reference(&format!("x2c_amfi/{}_random_density", self.stem))
                .unwrap()
                .data,
        )];
        if WITH_STAMP.contains(&name) {
            let d = fb_io::sad::builtin_sad_density(&self.test.basis_name, self.z).unwrap();
            out.push(("atomic", d));
        }
        out
    }

    fn block(&self, density: &[f64], c: f64) -> ([Vec<f64>; 3], f64) {
        let _serial = serial();
        let shells = self.stamp.shells_for(self.z).unwrap();
        let start = Instant::now();
        let h = block(self.z, shells, density, c).unwrap();
        (h, start.elapsed().as_secs_f64())
    }
}

#[test]
fn blocks_match_the_numpy_definition() {
    let c = molecules::light_speed().unwrap();
    for (name, set) in ATOMS.into_iter().chain(HEAVY) {
        let atom = AtomCase::load(name, set);
        let n = atom.n;
        for (label, d) in atom.densities(name) {
            let (got, seconds) = atom.block(&d, c);
            let file = format!("x2c_amfi/{}_{label}_h2e", atom.stem);
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n, 3], "{file}");
            let want: [Vec<f64>; 3] =
                [0, 1, 2].map(|k| want.data[k * n * n..(k + 1) * n * n].to_vec());
            let error = relative_error(&got, &want);
            let anti = largest(
                got.iter()
                    .flat_map(|g| (0..n * n).map(move |ij| g[ij] + g[(ij / n) + n * (ij % n)])),
            ) / largest(want.iter().flatten().copied());
            println!(
                "{file}: n {n:2}  {error:.2e} of the largest ({:.3e})  antisymmetry {anti:.1e}  \
                 ({seconds:.2} s)",
                largest(want.iter().flatten().copied())
            );
            assert!(error <= BLOCK_BAR, "{file}: {error:e}");
            assert!(anti <= BLOCK_BAR, "{file}: antisymmetry {anti:e}");
            if set != BasisName::CcPvdz {
                assert!(
                    seconds <= BLOCK_SECONDS,
                    "{name}'s block took {seconds:.1} s"
                );
            }
        }
    }
}

/// `r × ∇` over the real solid harmonics of `l` in the tree's order, `x, y,
/// z`, each `(2l + 1)²` column-major, real antisymmetric: `i L` over the
/// complex harmonics (Condon and Shortley's phases) carried to the real ones,
/// `S_m = ((−1)^m Y_m + Y_−m) / √2`, `S_−m = ((−1)^m Y_m − Y_−m) / (i √2)`,
/// `m > 0`.
fn angular_momentum(l: usize) -> [Vec<f64>; 3] {
    let (n, li) = (2 * l + 1, l as i32);
    let zero = c64::new(0.0, 0.0);
    // Y_m at m + l; the tree's p order is x, y, z = S_1, S_−1, S_0.
    let order: Vec<i32> = if l == 1 {
        vec![1, -1, 0]
    } else {
        (-li..=li).collect()
    };
    let half = 0.5_f64.sqrt();
    let mut u = vec![zero; n * n];
    for (column, &m) in order.iter().enumerate() {
        let (plus, minus) = ((li + m.abs()) as usize, (li - m.abs()) as usize);
        let sign = if m % 2 == 0 { half } else { -half };
        match m.signum() {
            0 => u[plus + n * column] = c64::new(1.0, 0.0),
            1 => {
                u[plus + n * column] = c64::new(sign, 0.0);
                u[minus + n * column] = c64::new(half, 0.0);
            }
            _ => {
                u[plus + n * column] = c64::new(0.0, -sign);
                u[minus + n * column] = c64::new(0.0, half);
            }
        }
    }
    // ⟨m + 1| L₊ |m⟩ = √(l(l + 1) − m(m + 1)).
    let raise = |m: i32| f64::from(li * (li + 1) - m * (m + 1)).sqrt();
    let element = |k: usize, a: usize, b: usize| {
        let (p, q) = (a as i32 - li, b as i32 - li);
        let up = if p == q + 1 { raise(q) } else { 0.0 };
        let down = if q == p + 1 { raise(p) } else { 0.0 };
        match k {
            0 => c64::new(0.5 * (up + down), 0.0),
            1 => c64::new(0.0, -0.5 * (up - down)),
            _ => c64::new(if p == q { f64::from(p) } else { 0.0 }, 0.0),
        }
    };
    [0, 1, 2].map(|k| {
        (0..n * n)
            .map(|at| {
                let mut sum = zero;
                for a in 0..n {
                    for b in 0..n {
                        sum += u[a + n * (at % n)].conj() * element(k, a, b) * u[b + n * (at / n)];
                    }
                }
                let value = c64::new(0.0, 1.0) * sum;
                assert!(value.im.abs() < 1e-14, "r × ∇ is real over real functions");
                value.re
            })
            .collect()
    })
}

#[test]
fn a_spherical_atoms_block_is_radial_times_angular_momentum() {
    let c = molecules::light_speed().unwrap();
    for (name, set) in HEAVY {
        let atom = AtomCase::load(name, set);
        let n = atom.n;
        let basis = atom.test.basis_in(set, Contraction::Contracted).unwrap();
        let start = Instant::now();
        let d = fb_stamps::sad_density(&basis, atom.test.molecule.atoms(), None).unwrap();
        let scf_seconds = start.elapsed().as_secs_f64();
        let (h, seconds) = atom.block(&d, c);
        let scale = largest(h.iter().flatten().copied());
        let shells: Vec<(usize, usize)> = basis
            .shells()
            .iter()
            .scan(0, |first, s| {
                let at = *first;
                *first += s.function_count_sphe() as usize;
                Some((at, s.angular_momentum() as usize))
            })
            .collect();
        let (mut worst, mut largest_radial) = (0.0_f64, [0.0_f64; 4]);
        for &(i, l) in &shells {
            for &(j, other) in &shells {
                let (rows, columns) = (2 * l + 1, 2 * other + 1);
                let sub = [0, 1, 2].map(|k| -> Vec<f64> {
                    (0..rows * columns)
                        .map(|at| h[k][(i + at % rows) + n * (j + at / rows)])
                        .collect()
                });
                if l != other {
                    worst = worst.max(largest(sub.into_iter().flatten()));
                    continue;
                }
                let momentum = angular_momentum(l);
                let dot = |a: &[Vec<f64>; 3], b: &[Vec<f64>; 3]| -> f64 {
                    a.iter()
                        .flatten()
                        .zip(b.iter().flatten())
                        .map(|(x, y)| x * y)
                        .sum()
                };
                // Σ_k ‖(r × ∇)_k‖² = l (l + 1)(2 l + 1), zero for an s pair.
                let norm = (l * (l + 1) * (2 * l + 1)) as f64;
                assert!((dot(&momentum, &momentum) - norm).abs() <= 1e-12 * norm.max(1.0));
                let radial = if l == 0 {
                    0.0
                } else {
                    dot(&momentum, &sub) / norm
                };
                largest_radial[l] = largest_radial[l].max(radial.abs());
                worst = worst.max(largest(
                    sub.iter()
                        .flatten()
                        .zip(momentum.iter().flatten())
                        .map(|(h, m)| h - radial * m),
                ));
            }
        }
        println!(
            "{}: {:.1e} of the largest ({scale:.3e}), largest radial numbers {largest_radial:.3?} \
             (SCF {scf_seconds:.1} s, block {seconds:.1} s)",
            atom.stem,
            worst / scale
        );
        assert!(
            largest_radial[1..].iter().all(|&x| x > 0.0),
            "{name}: p, d and f"
        );
        assert!(
            worst <= SPHERICAL_BAR * scale,
            "{name}: {:e}",
            worst / scale
        );
    }
}

#[test]
fn nonrelativistic_limit_is_amfi() {
    let c = 100.0 * molecules::light_speed().unwrap();
    for (name, set) in ATOMS {
        let atom = AtomCase::load(name, set);
        let (label, d) = atom.densities(name).pop().unwrap();
        let (got, _) = atom.block(&d, c);
        let contracted = atom.test.basis_in(set, Contraction::Contracted).unwrap();
        let want = {
            let _serial = serial();
            amfi::block(contracted.shells(), &d, c)
        };
        let error = relative_error(&got, &want);
        let loose = atom.test.basis_in(set, Contraction::Uncontracted).unwrap();
        let big = loose.nao_sphe() as usize;
        let t = unpack_lower(big, &kinetic(&loose));
        let t_max = largest((0..big).map(|i| t[i + big * i]));
        let bound = t_max / (c * c);
        println!(
            "{} ({label} D): c × 100 vs amfi::block {error:.3e} of the largest element; \
             bound max T / c² = {t_max:.4e} / {:.4e} = {bound:.3e}",
            atom.stem,
            c * c
        );
        assert!(
            error <= LIMIT_BAR && error <= bound,
            "{}: {error:e} (bar {LIMIT_BAR:e}, bound {bound:e})",
            atom.stem
        );
    }
}

#[test]
fn thioformaldehyde_hso_matches_the_generator() {
    let name = "thioformaldehyde";
    let c = molecules::light_speed().unwrap();
    let test = molecules::load(name).unwrap();
    let stamp = BasisName::CcPvdz.stamp().unwrap();
    let nao = test.basis(Contraction::Contracted).unwrap().nao_sphe() as usize;
    let start = Instant::now();
    let h_ao = {
        let _serial = serial();
        operator(&stamp, &test.molecule, c).unwrap()
    };
    let seconds = start.elapsed().as_secs_f64();
    let want = AXES.map(|k| {
        molecules::read_reference(&format!("x2c_amfi/{name}_h{k}_ao"))
            .unwrap()
            .data
    });
    assert_eq!(want[0].len(), nao * nao);
    let error = relative_error(&h_ao, &want);
    println!("{name}: AO triple {error:.2e} of the largest ({seconds:.2} s)");
    assert!(error <= SOC_BAR, "{name} AO: {error:e}");

    let stem = format!("spin_states/{name}");
    let meta: Value = molecules::read_json(&format!("{stem}.json")).unwrap();
    let (mut labels, mut multiplicity, mut vectors) = (vec![], vec![], vec![]);
    for state in meta["states"].as_array().unwrap() {
        let label = state["label"].as_str().unwrap().to_owned();
        let s = usize::try_from(state["S"].as_u64().unwrap()).unwrap();
        let nelec = [0, 1].map(|k| usize::try_from(state["nelec"][k].as_u64().unwrap()).unwrap());
        let ci = molecules::read_reference(&format!("{stem}_ci_{label}")).unwrap();
        vectors.push(CiVector::new(NCAS, nelec, ci.data).unwrap());
        multiplicity.push(2 * s + 1);
        labels.push(label);
    }
    let mo = molecules::read_reference(&format!("{stem}_mo_active"))
        .unwrap()
        .data;
    let h = active(&h_ao, &mo, nao);
    let got = matrix(&h, &multiplicity, |i, j| {
        if multiplicity[i] == multiplicity[j] {
            spin_densities(&vectors[i], &vectors[j]).difference
        } else {
            spin_flip_density(&vectors[i], &vectors[j])
        }
    });
    let read = |f: &str| {
        molecules::read_reference(&format!("x2c_amfi/{name}_{f}"))
            .unwrap()
            .data
    };
    let want: Vec<c64> = read("hso_re")
        .iter()
        .zip(&read("hso_im"))
        .map(|(&r, &i)| c64::new(r, i))
        .collect();
    assert_eq!(got.len(), 64, "8 × 8");
    let scale = largest(want.iter().map(|w| w.norm()));
    let error = largest(got.iter().zip(&want).map(|(g, w)| (g - w).norm())) / scale;
    println!("{name}: H^SO {error:.2e} of the largest ({scale:.3e} Eh)");
    assert!(error <= SOC_BAR, "{name} H^SO: {error:e}");

    let soc = norms(&got, &multiplicity);
    let want_soc = read("soc");
    let scale = largest(want_soc.iter().copied());
    let states = labels.len();
    for (i, bra) in labels.iter().enumerate() {
        for (j, ket) in labels.iter().enumerate().skip(i + 1) {
            let at = i + states * j;
            let error = (soc[at] - want_soc[at]).abs() / scale;
            println!(
                "{name} SOC({bra}, {ket}) = {:.4} cm-1, {error:.2e} relative",
                soc[at] * HARTREE_TO_CM
            );
            assert!(error <= SOC_BAR, "{name} SOC({bra}, {ket}): {error:e}");
        }
    }
}
