//! The heavy-atom spin-orbit table (#5652; `notes/soc_heavy.md` is the
//! account): Br and I ²P and HBr and HI's X¹Σ⁺–³Π manifold in #5639's
//! CASCI states (`reference/spin_states.py`), through `soc::matrix` and
//! `state_interaction`, under eight operators:
//!
//! | key | operator |
//! |-----|----------|
//! | `bp` | one-electron Breit–Pauli, bare charges (`soc::breit_pauli`) |
//! | `amfi` | Breit–Pauli AMFI (`amfi::operator`) |
//! | `x2c` | the X2C picture-changed one-electron operator (`x2c_soc`, atom-diagonal `X`, `R`, unscaled) |
//! | `x2c_snso` | the same with Boettger's SNSO |
//! | `x2c_amfi` | X2C-AMFI (`x2c_amfi::operator`) |
//! | `*_gauss` | the last three with every nucleus a Gaussian charge |
//!
//! The X2C rows take the atom-diagonal decoupling (`Decoupling::Dlu`), the
//! one `x2c_amfi::operator` takes, so the three differ by their
//! two-electron part alone. The Gaussian rows are assembled here from the
//! crate's public pieces (`dlu_parts_gaussian`, `gaussian_nucleus`,
//! `atomic_x2c` with `Nucleus::Gaussian`): the same arithmetic as the
//! point-nucleus library functions, which the point assembly is held to.
//!
//! The checks:
//!
//! - **The AO matrices against the generator** (HBr and HI, every set and
//!   contraction): `bp` vs `spin_states`' `int1e_pnucxp` triple and
//!   `amfi::operator` vs `reference/soc_heavy.py`'s one-centre restriction
//!   of the full mean field, 1e-8 of the triple's largest element (#5459's
//!   bar).
//! - **The assembly**: the point-nucleus assembly equals `x2c_soc`
//!   (unscaled and SNSO, every case), `amfi::operator` (hydrides) and
//!   `x2c_amfi::operator` (HBr, contracted cc-pVDZ), 1e-12 of the largest.
//! - **The table's internal checks** (the atoms, every operator): the
//!   splitting `state_interaction` gives equals `3ζ/2`, ζ from the
//!   operator's active p block (`notes/x2c_soc.md`'s one-configuration
//!   formula), 1e-8 relative; every level a Kramers pair to 1e-12 hartree.
//!
//! The numbers themselves are printed, not gated.
//!
//! An I mean field holds `so2e`'s `3 N⁴` array (N = 105, 2.9 GB) while it
//! is built: one array per (element, set), and only one at a time
//! (`SERIAL`).

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use faer::{Mat, MatRef};
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, BasisStamp};
use fb_core::types::Double3;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::atomic::{Nucleus, atomic_x2c};
use fb_relativistic::dlu::{Decoupling, DluParts, dlu_parts, dlu_parts_gaussian};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule, uncontracted};
use fb_relativistic::soc::{self, c64};
use fb_relativistic::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use fb_relativistic::state_interaction::{StateInteraction, p_splitting};
use fb_relativistic::x2c::uncontraction;
use fb_relativistic::x2c_soc::{Scaling, Source, snso_factor, x2c_soc};
use fb_relativistic::{amfi, gaussian_nucleus, pvp, so2e, x2c_amfi};
use serde_json::Value;

/// The cases: molecule and set, each contracted and uncontracted.
const CASES: [(&str, BasisName); 6] = [
    ("br", BasisName::CcPvdz),
    ("br", BasisName::X2cSvpAll),
    ("i", BasisName::X2cSvpAll),
    ("hbr", BasisName::CcPvdz),
    ("hbr", BasisName::X2cSvpAll),
    ("hi", BasisName::X2cSvpAll),
];
const OPERATORS: [&str; 8] = [
    "bp",
    "amfi",
    "x2c",
    "x2c_snso",
    "x2c_amfi",
    "x2c_gauss",
    "x2c_snso_gauss",
    "x2c_amfi_gauss",
];
const AXES: [&str; 3] = ["x", "y", "z"];
/// The AO triples against the generator, of the largest element (#5459).
const AO_BAR: f64 = 1e-8;
/// The assembly against the library functions, of the largest element.
const ASSEMBLY_BAR: f64 = 1e-12;
/// The ²P splitting against `3ζ/2`, relative.
const ZETA_BAR: f64 = 1e-8;
/// Each Kramers pair, hartree.
const KRAMERS_BAR: f64 = 1e-12;
/// Hartree to cm⁻¹ (CODATA 2018, PySCF's `HARTREE2WAVENUMBER`).
const HARTREE_TO_CM: f64 = 219_474.631_370_2;

static SERIAL: Mutex<()> = Mutex::new(());

/// Held while a heavy mean field is built.
fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `max |got − want|` over the triple, over `want`'s largest element.
fn relative_error(got: &[Vec<f64>; 3], want: &[Vec<f64>; 3]) -> f64 {
    let scale = largest(want.iter().flatten().copied());
    let diff = largest(
        got.iter()
            .zip(want)
            .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| a - b)),
    );
    diff / scale
}

fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}

/// `stamp` as the case places it: itself, or uncontracted.
fn stamp_in(set: BasisName, contraction: Contraction) -> BasisStamp {
    let stamp = set.stamp().unwrap();
    match contraction {
        Contraction::Contracted => stamp,
        Contraction::Uncontracted => uncontracted(&stamp),
    }
}

/// The Gaussian exponent of element `z`.
fn zeta(z: i32) -> f64 {
    gaussian_nucleus::zeta(gaussian_nucleus::mass_number(u32::try_from(z).unwrap()).unwrap())
}

/// One element's two-electron blocks in one set and contraction, over the
/// contracted functions of an atom: the Breit–Pauli AMFI block and the
/// X2C-AMFI block with a point and with a Gaussian nucleus.
struct Blocks {
    amfi: [Vec<f64>; 3],
    x2c_amfi: [Vec<f64>; 3],
    x2c_amfi_gauss: [Vec<f64>; 3],
}

/// Every contraction's [`Blocks`] of element `z` in `set`, from one `so2e`
/// array over the element's primitives (the same in both contractions):
/// at the atom's SAD density `D` (`fb_stamps::sad_density`, as the
/// operators take it), `G^k = (α²/2) [J − 3/2 (K1 + K2)]^k [P D Pᵀ]` over
/// the primitives, then `Pᵀ G P` (AMFI, as `amfi::block` over the
/// contracted shells) and `Pᵀ (XR)ᵀ G XR P` (`x2c_amfi::block`), `X`, `R`
/// of `atomic_x2c` with each nucleus.
fn element_blocks(z: i32, set: BasisName, c: f64) -> Vec<(Contraction, Blocks)> {
    let element = Element::from_z(u8::try_from(z).unwrap()).unwrap();
    let origin = Double3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    let molecule = Molecule::new(
        vec![Atom {
            position: origin,
            element,
        }],
        0,
        1,
    );
    let loose = stamp_in(set, Contraction::Uncontracted);
    let primitives = uncontraction(&loose, &molecule).unwrap();
    let big = primitives.n_uncontracted;
    let start = Instant::now();
    let integrals = so2e::one_center(primitives.basis.shells());
    let seconds = start.elapsed().as_secs_f64();
    let shells = loose.shells_for(z).unwrap();
    let xr = [Nucleus::Point, Nucleus::Gaussian { zeta: zeta(z) }].map(|nucleus| {
        let x2c = atomic_x2c(z, shells, c, nucleus).unwrap();
        assert_eq!(
            x2c.nao(),
            big,
            "Z={z}: the atom's X2C covers the primitives"
        );
        let (x, r) = (x2c.expand(|b| &b.x), x2c.expand(|b| &b.r));
        to_vec(
            &(MatRef::from_column_major_slice(&x, big, big)
                * MatRef::from_column_major_slice(&r, big, big)),
        )
    });
    let scale = 0.5 / (c * c);
    let out = Contraction::ALL
        .map(|contraction| {
            let stamp = stamp_in(set, contraction);
            let u = uncontraction(&stamp, &molecule).unwrap();
            assert_eq!(u.n_uncontracted, big, "Z={z}: one primitive set");
            let small = u.n_contracted;
            let basis = stamp.primitive_normalized().place(&molecule).unwrap();
            let d = fb_stamps::sad_density(
                &basis,
                molecule.atoms(),
                Some(fb_io::sad::builtin_sad_density),
            )
            .unwrap();
            let p = MatRef::from_column_major_slice(&u.p, big, small);
            let d_prim =
                to_vec(&(p * MatRef::from_column_major_slice(&d, small, small) * p.transpose()));
            let mean = integrals.contract(&d_prim);
            let g: [Vec<f64>; 3] = [0, 1, 2].map(|k| {
                mean.j[k]
                    .iter()
                    .zip(&mean.k1[k])
                    .zip(&mean.k2[k])
                    .map(|((j, k1), k2)| scale * (j - 1.5 * (k1 + k2)))
                    .collect()
            });
            let fold = |xr: &[f64]| -> [Vec<f64>; 3] {
                let xr = MatRef::from_column_major_slice(xr, big, big);
                g.each_ref().map(|gk| {
                    let gk = MatRef::from_column_major_slice(gk, big, big);
                    u.contract(&to_vec(&(xr.transpose() * gk * xr)))
                })
            };
            let blocks = Blocks {
                amfi: g.each_ref().map(|gk| u.contract(gk)),
                x2c_amfi: fold(&xr[0]),
                x2c_amfi_gauss: fold(&xr[1]),
            };
            (contraction, blocks)
        })
        .into_iter()
        .collect();
    println!(
        "Z={z} {}: N {big}, so2e {seconds:.1} s, all blocks {:.1} s",
        set.label(),
        start.elapsed().as_secs_f64()
    );
    out
}

/// `base` plus each atom's block of `pick` on its diagonal.
fn with_blocks(
    base: [Vec<f64>; 3],
    basis: &BasisSet,
    molecule: &Molecule,
    blocks: &BTreeMap<i32, Blocks>,
    pick: impl Fn(&Blocks) -> &[Vec<f64>; 3],
) -> [Vec<f64>; 3] {
    let mut h = base;
    let nao = basis.nao_sphe() as usize;
    for (a, atom) in molecule.atoms().iter().enumerate() {
        let first = basis.atom_shell_offset(a as u32) as usize;
        let count = basis.atom_shell_count(a as u32) as usize;
        let offset = basis.ao_offset_sphe(first as u32) as usize;
        let n: usize = basis.shells()[first..first + count]
            .iter()
            .map(|s| s.function_count_sphe() as usize)
            .sum();
        let block = pick(&blocks[&nuclear_charge(atom)]);
        assert!(block.iter().all(|b| b.len() == n * n), "the block's size");
        for (hk, bk) in h.iter_mut().zip(block) {
            for j in 0..n {
                for i in 0..n {
                    hk[(offset + i) + nao * (offset + j)] += bk[i + n * j];
                }
            }
        }
    }
    h
}

/// The picture-changed one-electron operator from `parts`' atom-diagonal
/// `X`, `R` and the nine `G_ab` (`components`) over its uncontracted set:
/// `Pᵀ [Rᵀ Xᵀ (pV×p)_k X R / 2c²] P`, each element times its SNSO factor
/// (`labels`) when `snso`: `x2c_soc`'s arithmetic, any nucleus.
fn picture_changed(
    parts: &DluParts,
    components: &[Vec<f64>; 9],
    labels: &[(i32, f64)],
    c: f64,
    snso: bool,
) -> [Vec<f64>; 3] {
    let n = parts.uncontraction.n_uncontracted;
    let xr = MatRef::from_column_major_slice(&parts.x, n, n)
        * MatRef::from_column_major_slice(&parts.r, n, n);
    let scale = faer::Scale(0.5 / (c * c));
    pvp::pvxp(components).map(|g| {
        let g = MatRef::from_column_major_slice(&g, n, n);
        let mut m = to_vec(&(xr.transpose() * g * &xr * scale));
        if snso {
            for (j, &(l_nu, z_nu)) in labels.iter().enumerate() {
                for (i, &(l_mu, z_mu)) in labels.iter().enumerate() {
                    m[i + n * j] *= snso_factor(l_mu, z_mu, l_nu, z_nu);
                }
            }
        }
        parts.uncontraction.contract(&m)
    })
}

/// Each uncontracted AO's `(l, Z)`, `x2c::uncontraction`'s order.
fn labels(stamp: &BasisStamp, molecule: &Molecule) -> Vec<(i32, f64)> {
    let loose = uncontracted(stamp);
    let mut out = Vec::new();
    for atom in molecule.atoms() {
        let z = nuclear_charge(atom);
        for shell in loose.shells_for(z).unwrap() {
            let l = shell.angular_momentum();
            out.extend(std::iter::repeat_n(
                (l, f64::from(z)),
                shell.function_count_sphe() as usize,
            ));
        }
    }
    out
}

/// One case: the molecule, its placed basis, and #5639's states.
struct Case {
    test: TestMolecule,
    set: BasisName,
    contraction: Contraction,
    stem: String,
    basis: BasisSet,
    labels: Vec<String>,
    energies: Vec<f64>,
    multiplicity: Vec<usize>,
    vectors: Vec<CiVector>,
    mo_active: Vec<f64>,
}

impl Case {
    fn load(name: &str, set: BasisName, contraction: Contraction) -> Self {
        let test = molecules::load(name).unwrap();
        let stem = test.case(set, contraction);
        let meta: Value = molecules::read_json(&format!("spin_states/{stem}.json")).unwrap();
        let ncas = usize::try_from(meta["ncas"].as_u64().unwrap()).unwrap();
        let (mut labels, mut energies, mut multiplicity, mut vectors) =
            (vec![], vec![], vec![], vec![]);
        for state in meta["states"].as_array().unwrap() {
            let label = state["label"].as_str().unwrap().to_owned();
            let two_s = (2.0 * state["S"].as_f64().unwrap()).round();
            let nelec =
                [0, 1].map(|k| usize::try_from(state["nelec"][k].as_u64().unwrap()).unwrap());
            let ci = molecules::read_reference(&format!("spin_states/{stem}_ci_{label}")).unwrap();
            vectors.push(CiVector::new(ncas, nelec, ci.data).unwrap());
            multiplicity.push(two_s as usize + 1);
            energies.push(state["energy"].as_f64().unwrap());
            labels.push(label);
        }
        let mo_active = molecules::read_reference(&format!("spin_states/{stem}_mo_active"))
            .unwrap()
            .data;
        let basis = test.basis_in(set, contraction).unwrap();
        Self {
            test,
            set,
            contraction,
            stem,
            basis,
            labels,
            energies,
            multiplicity,
            vectors,
            mo_active,
        }
    }

    fn nao(&self) -> usize {
        self.basis.nao_sphe() as usize
    }

    fn is_atom(&self) -> bool {
        self.test.molecule.atoms().len() == 1
    }

    /// The case's AO triple under each of [`OPERATORS`], in order.
    fn operators(&self, blocks: &BTreeMap<i32, Blocks>, c: f64) -> Vec<[Vec<f64>; 3]> {
        let molecule = &self.test.molecule;
        let stamp = stamp_in(self.set, self.contraction);
        let bp = soc::breit_pauli(&self.basis, &soc::nuclear_charges(molecule, &[]), c);
        let amfi = with_blocks(bp.clone(), &self.basis, molecule, blocks, |b| &b.amfi);
        let labels = labels(&stamp, molecule);

        // The point assembly, held to x2c_soc.
        let parts = dlu_parts(&stamp, molecule, c, Decoupling::Dlu).unwrap();
        let point = pvp::components(&parts.uncontraction.basis, &point_charges(molecule));
        let x2c = picture_changed(&parts, &point, &labels, c, false);
        let snso = picture_changed(&parts, &point, &labels, c, true);
        for (scaling, mine) in [(Scaling::Bare, &x2c), (Scaling::Snso, &snso)] {
            let want = x2c_soc(
                &stamp,
                molecule,
                c,
                Source::Atomic(Decoupling::Dlu),
                scaling,
            )
            .unwrap()
            .contracted();
            let error = relative_error(mine, &want);
            println!("{} assembly vs x2c_soc {scaling:?}: {error:.1e}", self.stem);
            assert!(
                error <= ASSEMBLY_BAR,
                "{} {scaling:?}: {error:e}",
                self.stem
            );
        }
        let x2c_amfi = with_blocks(x2c.clone(), &self.basis, molecule, blocks, |b| &b.x2c_amfi);

        let parts = dlu_parts_gaussian(&stamp, molecule, c, Decoupling::Dlu).unwrap();
        let nuclei = gaussian_nucleus::nuclei(molecule).unwrap();
        let gauss = gaussian_nucleus::components(&parts.uncontraction.basis, &nuclei);
        let x2c_gauss = picture_changed(&parts, &gauss, &labels, c, false);
        let snso_gauss = picture_changed(&parts, &gauss, &labels, c, true);
        let x2c_amfi_gauss = with_blocks(x2c_gauss.clone(), &self.basis, molecule, blocks, |b| {
            &b.x2c_amfi_gauss
        });
        vec![
            bp,
            amfi,
            x2c,
            snso,
            x2c_amfi,
            x2c_gauss,
            snso_gauss,
            x2c_amfi_gauss,
        ]
    }

    /// `soc::active` of `h_ao` over the case's active orbitals.
    fn active(&self, h_ao: &[Vec<f64>; 3]) -> [Vec<f64>; 3] {
        soc::active(h_ao, &self.mo_active, self.nao())
    }

    fn hso(&self, h_active: &[Vec<f64>; 3]) -> Vec<c64> {
        soc::matrix(h_active, &self.multiplicity, |i, j| {
            let (bra, ket) = (&self.vectors[i], &self.vectors[j]);
            if self.multiplicity[i] == self.multiplicity[j] {
                spin_densities(bra, ket).difference
            } else {
                spin_flip_density(bra, ket)
            }
        })
    }

    fn index(&self, label: &str) -> usize {
        self.labels.iter().position(|l| l == label).unwrap()
    }
}

/// `ζ = √(Σ_k ‖h^k‖²_F / 6)` of an active p block (`notes/x2c_soc.md`).
fn zeta_of(h_active: &[Vec<f64>; 3]) -> f64 {
    (h_active.iter().flatten().map(|x| x * x).sum::<f64>() / 6.0).sqrt()
}

/// The elements of every case's set, each's blocks computed once.
fn all_blocks(c: f64) -> BTreeMap<(i32, &'static str, &'static str), Blocks> {
    let mut out = BTreeMap::new();
    for (set, elements) in [
        (BasisName::CcPvdz, &[1, 35][..]),
        (BasisName::X2cSvpAll, &[1, 35, 53][..]),
    ] {
        for &z in elements {
            let _guard = serial();
            for (contraction, blocks) in element_blocks(z, set, c) {
                out.insert((z, set.label(), contraction.label()), blocks);
            }
        }
    }
    out
}

#[test]
fn ao_matrices_match_the_generator() {
    let c = molecules::light_speed().unwrap();
    let (mut worst_bp, mut worst_amfi) = (0.0_f64, 0.0_f64);
    for (name, set) in CASES {
        for contraction in Contraction::ALL {
            let test = molecules::load(name).unwrap();
            if test.molecule.atoms().len() == 1 {
                continue;
            }
            let stem = test.case(set, contraction);
            let basis = test.basis_in(set, contraction).unwrap();
            let read = |file: &str| {
                AXES.map(|k| {
                    molecules::read_reference(&format!("{file}_h{k}_ao"))
                        .unwrap()
                        .data
                })
            };
            let bp = soc::breit_pauli(&basis, &soc::nuclear_charges(&test.molecule, &[]), c);
            let error = relative_error(&bp, &read(&format!("spin_states/{stem}_pnucxp")));
            worst_bp = worst_bp.max(error);
            assert!(error <= AO_BAR, "{stem} bp: {error:e}");
            let start = Instant::now();
            let got = {
                let _guard = serial();
                amfi::operator(&basis, &test.molecule, c).unwrap()
            };
            let seconds = start.elapsed().as_secs_f64();
            let amfi_error = relative_error(&got, &read(&format!("soc_heavy/{stem}_amfi")));
            worst_amfi = worst_amfi.max(amfi_error);
            println!("{stem}: bp {error:.1e}, amfi::operator {amfi_error:.1e} ({seconds:.1} s)");
            assert!(amfi_error <= AO_BAR, "{stem} amfi: {amfi_error:e}");
        }
    }
    println!("worst: bp {worst_bp:.1e}, amfi {worst_amfi:.1e}");
}

#[test]
fn the_table() {
    let c = molecules::light_speed().unwrap();
    let start = Instant::now();
    let blocks = all_blocks(c);
    println!("blocks: {:.1} s", start.elapsed().as_secs_f64());
    let (mut worst_zeta, mut worst_kramers) = (0.0_f64, 0.0_f64);
    for (name, set) in CASES {
        for contraction in Contraction::ALL {
            let case = Case::load(name, set, contraction);
            let elements: BTreeMap<i32, Blocks> = case
                .test
                .molecule
                .atoms()
                .iter()
                .map(|a| {
                    let z = nuclear_charge(a);
                    let b = &blocks[&(z, set.label(), contraction.label())];
                    let copy = Blocks {
                        amfi: b.amfi.clone(),
                        x2c_amfi: b.x2c_amfi.clone(),
                        x2c_amfi_gauss: b.x2c_amfi_gauss.clone(),
                    };
                    (z, copy)
                })
                .collect();
            let operators = case.operators(&elements, c);

            // The assembly against the library's operators.
            if !case.is_atom() {
                let want = {
                    let _guard = serial();
                    amfi::operator(&case.basis, &case.test.molecule, c).unwrap()
                };
                let error = relative_error(&operators[1], &want);
                println!("{} assembly vs amfi::operator: {error:.1e}", case.stem);
                assert!(error <= ASSEMBLY_BAR, "{} amfi: {error:e}", case.stem);
            }
            if case.stem == "hbr_contracted" {
                let stamp = stamp_in(set, contraction);
                let want = {
                    let _guard = serial();
                    x2c_amfi::operator(&stamp, &case.test.molecule, c).unwrap()
                };
                let error = relative_error(&operators[4], &want);
                println!("{} assembly vs x2c_amfi::operator: {error:.1e}", case.stem);
                assert!(error <= ASSEMBLY_BAR, "{} x2c_amfi: {error:e}", case.stem);
            }

            for (op, h_ao) in OPERATORS.iter().zip(&operators) {
                let h = case.active(h_ao);
                let hso = case.hso(&h);
                let si = StateInteraction::new(&case.energies, &case.multiplicity, &hso).unwrap();
                let levels = si.levels();
                if case.is_atom() {
                    let splitting = p_splitting(levels);
                    let want = 1.5 * zeta_of(&h);
                    let error = (splitting - want).abs() / want;
                    worst_zeta = worst_zeta.max(error);
                    for pair in levels.chunks(2) {
                        let gap = pair[1] - pair[0];
                        worst_kramers = worst_kramers.max(gap);
                        assert!(gap <= KRAMERS_BAR, "{} {op} Kramers: {gap:e}", case.stem);
                    }
                    println!(
                        "TABLE {} {op}: 2P1/2 - 2P3/2 {:.2} cm-1 (vs 3zeta/2 {error:.1e})",
                        case.stem,
                        splitting * HARTREE_TO_CM
                    );
                    assert!(error <= ZETA_BAR, "{} {op} 3ζ/2: {error:e}", case.stem);
                } else {
                    let norms = soc::norms(&hso, &case.multiplicity);
                    let states = case.labels.len();
                    let x = case.index("singlet0");
                    let coupling = ["triplet0", "triplet1"]
                        .iter()
                        .map(|t| norms[x + states * case.index(t)].powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let lowest = levels[0];
                    println!(
                        "TABLE {} {op}: X-3Pi {:.2} cm-1; levels - lowest {}",
                        case.stem,
                        coupling * HARTREE_TO_CM,
                        levels
                            .iter()
                            .map(|e| format!("{:.1}", (e - lowest) * HARTREE_TO_CM))
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
            }
        }
    }
    println!(
        "worst: 3zeta/2 {worst_zeta:.1e}, Kramers {worst_kramers:.1e}; {:.1} s",
        start.elapsed().as_secs_f64()
    );
}
