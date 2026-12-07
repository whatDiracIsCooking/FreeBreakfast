//! `EriManager::cubic`, E3's three-centre part `Σ Γ d³(mn|P)` (tier 4),
//! on a skew water in cc-pVDZ / cc-pVDZ-JKFIT and a skew ZnH2 in def2-SVP
//! / def2-universal-JKFIT, whose zinc carries orbital d and f shells and
//! aux shells through i, the cubic kernels' reach, unscreened. Each run is
//! a plan of two steps on GPU 0, as the steps run them: one that builds the
//! manager's B from the host's metric, and a probe.
//!
//! **The Γ.** The call's Γ has the DF-RHF form at seeded numbers: orbitals
//! C (`n_ao × n_occ`) and pairs c (`n_aux × n_occ × n_occ`, symmetric in
//! the two occupied indices), each entry in ±½, the store c against `L = R
//! = C` at s = −1, and the pair `(d, D)`, `d = 2 Σ_i c_ii`, `D = 2 C Cᵀ`.
//! The pass is linear in Γ, so any Γ of the pass's form checks it the same;
//! the SCF's is the step's (#2804).
//!
//! **Why c is not fitted.** Fitted pairs, `c = L⁻ᵀ (C|B|C)` by
//! `EriManager::transform` and `EriManager::fit`, are formed again by every
//! run, so a check against a committed reference would carry the fit's
//! rounding, which a run on the same card does not repeat to the bit and a
//! run on another card does not repeat at all. The solve through the
//! metric's factor moves c by about `ε κ(M)` of itself. Carried through Γ,
//! which is linear in c, to an element, that is a random walk of the N
//! products below, each moved by `ε κ(M)` of the term scale, so `ε √N κ(M)
//! t`, t the parts' largest elements: the perturbation is a Γ of its own,
//! and translational invariance cancels its centres' terms as it cancels
//! Γ's. κ(M) is 2.4e6 on the water and 2.1e8 on ZnH2, so that term is
//! 5e-6 and 4e-3, five to seven orders over every other term here, and a
//! bar holding it would hold nothing. #2802's floor, `2 ε √N κ t` at κ of
//! about 100, covered it as measured (the water's guard moved 6.8e-12 on
//! the gfx1200 against a reference taken on the RTX 3080) but not by
//! derivation (#2842). Seeded pairs are the same doubles in the generator
//! and in every check, so the term is zero by construction, and no floor
//! is kept for it. The fit is held by its own tests.
//!
//! **One evaluation's rounding** at an element is `ε √N κ_e t_e`. The
//! element sums the `N = n_ao² n_aux` products of Γ with its integrals'
//! derivatives, each formed in Cartesians and carried to the solid
//! harmonics of its three shells by columns whose 2-norm `κ_l` grows with l
//! (1 at s and p, 1.7 at d, 3.9 at f, 6.9 at g and 31 at i), added
//! atomically in no fixed order: a random walk of N adds, each rounded at
//! `ε κ_e` of the accumulator's scale `t_e`.
//!
//! - **t_e is the largest centres' term reaching the element**, not the
//!   element itself. The kernels add each centre's component of a cell
//!   atomically: the bra's, the ket's, and the aux centre's, which is
//!   minus the other two. So where two or three of an element's indices
//!   are on one atom, its adds carry the centres' terms, and translational
//!   invariance cancels them down to the element. #2802's analysis read t
//!   off the elements and left this out (#2835).
//!   - In ZnH2's Zn–Zn–Zn block the cubic's centres' terms reach 2.1e5
//!     against elements of up to 254, and the Hessian's reach 6.5e4
//!     against 160 (6.4e5 and 1.8e5 at #2835's fitted Γ).
//!   - t_e is read off one launch per class and aux momentum that sends
//!     each centre's terms to an atom of its own (`centres`), as
//!     `fb-integrals`' `three_center_cubic.rs` reads its `t_T`. The launch
//!     runs at the pass's Γ, formed on the host from the same `(c, C, d,
//!     D)` (`gamma`). On ZnH2 its tensor summed over the centres matched
//!     the manager's to 2.5e-8 of 127 (#2835).
//! - **κ_e is taken over the triples of atoms that hold every atom of the
//!   element's indices.** Those are the only cells that add into it, and
//!   a triple all on one atom is among them: a displacement moves no such
//!   triple, but an evaluation still adds and rounds its cells' terms.
//!
//! **Two evaluations' roundings**, `2 ε √N κ_e t_e` at each element, hold
//! four checks, each two evaluations of the same products at the same Γ
//! added in another order:
//!
//! - **The guard**: the undisplaced explicit pass against the reference's.
//!   A change to the Hessian's kernels or Γ's gemms moves it, and it fails
//!   naming the command that writes the reference again.
//! - **The Hessian beside the cubic** (`CubicInto::hessian`) against
//!   `EriManager::hessian`'s at the same Γ.
//! - **The fused pass** against the split pass's two parts summed. It is
//!   made with the split pass's scratch, so a call made twice with one
//!   scratch is held too.
//! - **Symmetry**: the tensor under every permutation of its indices.
//!
//! #2835 held these to the larger of that bar and #2802's `2 ε √N κ t`,
//! at the parts' t, as the only cover of the fit's term. With the fit out,
//! that floor covers no term, and it is gone.
//!
//! **The difference.** The tensor's slice z is the derivative along
//! coordinate z of `EriManager::hessian`'s explicit pass at the **same**
//! Γ: the same `(c, C, d, D)`, every number of them, at the geometry moved
//! by δ along z, its basis functions with their atoms. It is committed
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"): `tests/data/cubic_explicit_device_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). For each
//! case it holds the explicit pass at the undisplaced geometry, the guard's
//! value, then the central difference `(f(h) − f(−h)) / 2h` at h = 1e-4
//! bohr, and the third difference `(f(2a) − 2 f(a) + 2 f(−a) − f(−2a)) /
//! 2a³` at a = 2e-2, each `(3 n_atom)²`. Element `(z, x, y)` of the slice
//! is held to element `(x, y)` of the difference at twice the sum of:
//!
//! - **Truncation** `h² max|f‴| / 6`, f‴ from the third difference, an
//!   estimate whose own error is `O(a²)` of it. Its rounding, `3 ε_f / a³`
//!   at an element, adds `ε_f h² / 2a³` to the truncation, under 1e-7 of
//!   the rounding below.
//! - **The difference's rounding** `ε_f / h`, `ε_f` one evaluation's
//!   rounding at the Hessian's element `(x, y)`: f(h) and f(−h) are two
//!   evaluations, and Γ is the same doubles at both.
//! - **The analytic side's** rounding, one evaluation's at the tensor's
//!   element `(z, x, y)`.
//!
//! Where the Hessian's two indices are both on Zn, its centres' terms make
//! `ε_f / h` the largest term by far: a bar of up to 9.5e-2 against
//! elements of up to 144, a check of about a part in a thousand there.
//! #2802 held every element at the parts' t and missed it. Every other
//! element is held at its own bar, at most 6.4e-5 on ZnH2 and 1.4e-6 on
//! the water. The check names how many elements lie over ten times their
//! bar, every one of the 81 on both molecules, and fails if none does. A larger h would trade that
//! sub-block's rounding for every other element's truncation, and a
//! Richardson step needs a fifth derivative the reference does not hold;
//! neither is taken.
//!
//! Taken on the RTX 3080 (debug) at the seeded Γ: the water's slice within
//! 5.4e-7 of the difference against a bar of 1.3e-6, the truncation the
//! bar's largest term; ZnH2's within 3.0e-7 against 1.1e-5. The other
//! checks are each under 0.13 of their bars. One cubic call is 0.16 s on
//! the water and 1.5 s on ZnH2, about four Hessians' work, and the centres'
//! terms 0.2 s and 5.2 s, so neither case is a slow one.
//!
//! On the gfx1200 (debug), against the reference taken on the RTX 3080: the
//! same slices; the guard moved 4.6e-3 of its bar on the water and 2.3e-4
//! on ZnH2, and the other checks are each under 0.1 of their bars.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::fd;

use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{
    CubicInto, EriDims, EriManager, HessianInto, ResidentScratch, for_each_pair,
};
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at,
    bra_at, centre_at, check_library, ket_at, mmd_records, rank_at, rec_begin_at, shells_len,
    tables_len, three_center_cubic_class, three_center_hessian_class,
};

/// The difference's step and the third difference's, bohr.
const H: f64 = 1e-4;
const A: f64 = 2e-2;
/// The seed of C.
const SEED: u64 = 0x2802;

/// One molecule's case.
struct Case {
    molecule: Molecule,
    sets: (&'static str, &'static str),
    n_occ: usize,
    /// The coordinate the difference is taken along.
    z: usize,
}

/// A water with no symmetry, bohr: `fb-integrals`' kernel tests' own.
fn water() -> Case {
    Case {
        molecule: placed(
            "3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
            &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
        ),
        sets: ("cc-pvdz", "cc-pvdz-jkfit"),
        n_occ: 5,
        z: 4,
    }
}

/// A zinc dihydride with no symmetry, bohr, as the kernel tests' own: Zn's
/// d and f orbital shells and its aux shells through i.
fn zinc_hydride() -> Case {
    Case {
        molecule: placed(
            "3\n\nZn 0 0 0\nH 0 0 1\nH 0 1 0\n",
            &[[0.0, 0.0, 0.0], [2.29, 0.34, -1.71], [-2.21, 0.56, -1.79]],
        ),
        sets: ("def2-svp", "def2-universal-jkfit"),
        n_occ: 16,
        z: 2,
    }
}

/// The molecule of `xyz` with its atoms at `at`, bohr.
fn placed(xyz: &str, at: &[[f64; 3]]) -> Molecule {
    let m = fb_io::xyz::parse_xyz(xyz, 0, 1).expect("an XYZ");
    moved(&m, at)
}

fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
    let atoms = (m.atoms().iter().zip(at))
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// `m` moved by δ along coordinate z.
fn displaced(m: &Molecule, z: usize, delta: f64) -> Molecule {
    let mut at: Vec<[f64; 3]> = (m.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    at[z / 3][z % 3] += delta;
    moved(m, &at)
}

fn bases(m: &Molecule, (orbital, aux): (&str, &str)) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis(orbital)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis(aux)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    (basis, aux)
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let packed = fb_integrals_host::df_metric::metric(aux);
    let q = aux.nao_sphe() as usize;
    let mut m = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            m[p + q * r] = v;
            m[r + q * p] = v;
        }
    }
    m
}

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`
/// over its Cartesian functions.
fn kappa(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// Each atom's highest momentum in `basis`.
fn highest(basis: &BasisSet) -> Vec<i32> {
    (0..basis.natoms())
        .map(|atom| {
            let first = basis.atom_shell_offset(atom) as usize;
            basis.shells()[first..first + basis.atom_shell_count(atom) as usize]
                .iter()
                .map(|s| s.angular_momentum())
                .max()
                .unwrap_or(0)
        })
        .collect()
}

/// `κ_e`, the largest `κ_la κ_lb κ_lP` over the triples of atoms (bra,
/// ket, aux) that hold every one of `atoms`, an element's indices' atoms:
/// the only cells that add into it, a triple all on one atom among them
/// (module docs). `kl` is `κ_l` by l.
fn growth_at(basis: &BasisSet, aux: &BasisSet, kl: &[f64], atoms: &[usize]) -> f64 {
    let (lo, lx) = (highest(basis), highest(aux));
    let n = lo.len();
    let mut growth = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                if atoms.iter().all(|&x| x == a || x == b || x == c) {
                    let k = kl[lo[a] as usize] * kl[lo[b] as usize] * kl[lx[c] as usize];
                    growth = growth.max(k);
                }
            }
        }
    }
    growth
}

/// Γ as the pass forms it from `(c, C, d, D)` (module docs), element
/// `(m, n, P)` at `(m n_ao + n) n_aux + P`, the kernels' layout: `d_P D_mn
/// + 2 s Σ_ij c_Pij C_mi C_nj` at s = −1.
fn gamma(c: &[f64], orbitals: &[f64], (n, q, o): (usize, usize, usize)) -> Vec<f64> {
    let d: Vec<f64> = (0..q)
        .map(|p| 2.0 * (0..o).map(|i| c[p + q * (i + o * i)]).sum::<f64>())
        .collect();
    let dens = density(orbitals, n, o);
    // Y_P,i,n = Σ_j c_Pij C_nj.
    let mut y = vec![0.0; q * o * n];
    for k in 0..n {
        for j in 0..o {
            let cj = orbitals[k + n * j];
            for i in 0..o {
                for p in 0..q {
                    y[p + q * (i + o * k)] += c[p + q * (i + o * j)] * cj;
                }
            }
        }
    }
    let mut g = vec![0.0; n * n * q];
    for m in 0..n {
        for k in 0..n {
            for p in 0..q {
                let x: f64 = (0..o)
                    .map(|i| orbitals[m + n * i] * y[p + q * (i + o * k)])
                    .sum();
                g[(m * n + k) * q + p] = d[p] * dens[m + n * k] - 2.0 * x;
            }
        }
    }
    g
}

/// Each shell's atom.
fn shell_atoms(basis: &BasisSet) -> Vec<i32> {
    let mut atom_of = vec![0; basis.nshells() as usize];
    for a in 0..basis.natoms() {
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        atom_of[first..first + count].fill(a as i32);
    }
    atom_of
}

/// The largest centres' term reaching each element of the Hessian's
/// explicit pass and of the cubic's at `gamma` (module docs). Each kernel
/// is launched as `fb-integrals`' `three_center_cubic.rs` launches it to
/// read its `t_T`: every class against the aux shells of each momentum, a
/// cell a shell pair against an aux shell, its ket's atom moved on by
/// `n_atom` and its aux shell's by `2 n_atom`, so each centre's terms land
/// apart in a `(9 n_atom)ⁿ` result. The cells are left whole, since a
/// centres' term is a sum over the cells whatever their cut. Then, for each
/// element of the `(3 n_atom)ⁿ` sum, the largest of the `3ⁿ` centres' terms
/// it is the sum of.
fn centres(basis: &BasisSet, aux: &BasisSet, gamma: &[f64]) -> [Vec<f64>; 2] {
    check_library().expect("the library is the bindings'");
    let ledger = Ledger::new(
        Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
        Backing::Real,
        vec![0],
        false,
    );
    let budget = ledger.budget("centres");
    let stream = Stream::new(0);
    let up = |data: &[f64]| {
        let mut h = budget.pinned::<f64>(0, data.len());
        h.copy_from_slice(data);
        let mut d = budget.device::<f64>(0, data.len());
        drop(stream.upload(&mut d, h).unwrap().sync().unwrap());
        d
    };

    // The orbital shells' records, a class at a time, and each class's
    // pairs: record range, spherical offsets, atoms.
    let shells = basis.shells();
    let n_shell = shells.len();
    let n_prim: usize = shells.iter().map(|s| s.nprimitives() as usize).sum();
    let mut h_shells = vec![0.0; shells_len(n_shell, n_prim)];
    let mut prim = 0;
    for (s, shell) in shells.iter().enumerate() {
        for p in shell.primitives() {
            h_shells[prim] = p.exponent;
            h_shells[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        let c = shell.center();
        for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
            h_shells[centre_at(n_shell, n_prim, axis) + s] = x;
        }
    }
    let d_shells = up(&h_shells);
    let mut ls: Vec<(i32, i32)> = Vec::new();
    let mut by_class: Vec<Vec<(u32, u32)>> = Vec::new();
    for_each_pair(basis, |la, lb, bra, ket| {
        match ls.iter().position(|&c| c == (la, lb)) {
            Some(c) => by_class[c].push((bra, ket)),
            None => {
                ls.push((la, lb));
                by_class.push(vec![(bra, ket)]);
            }
        }
    });
    let mut rank = vec![0; n_shell];
    let mut rank_of_l = [0i32; 16];
    for (s, shell) in shells.iter().enumerate() {
        let l = shell.angular_momentum() as usize;
        rank[s] = rank_of_l[l];
        rank_of_l[l] += 1;
    }
    let atom_of = shell_atoms(basis);
    let mut classes = Vec::new();
    for ((la, lb), class_pairs) in ls.into_iter().zip(by_class) {
        let n_pairs = class_pairs.len();
        let mut t = vec![0; tables_len(n_shell, n_pairs)];
        let mut p = 0;
        for (s, shell) in shells.iter().enumerate() {
            p += shell.nprimitives() as i32;
            t[s + 1] = p;
            t[ao_offset_at(n_shell) + s] = basis.ao_offset_cart(s as u32) as i32;
            t[rank_at(n_shell) + s] = rank[s];
        }
        let mut pairs = Vec::new();
        let mut rec = 0;
        for (k, &(bra, ket)) in class_pairs.iter().enumerate() {
            let n =
                (shells[bra as usize].nprimitives() * shells[ket as usize].nprimitives()) as i32;
            t[rec_begin_at(n_shell) + k + 1] = rec + n;
            t[bra_at(n_shell, n_pairs) + k] = bra as i32;
            t[ket_at(n_shell, n_pairs) + k] = ket as i32;
            pairs.push([
                rec,
                rec + n,
                basis.ao_offset_sphe(bra) as i32,
                basis.ao_offset_sphe(ket) as i32,
                atom_of[bra as usize],
                atom_of[ket as usize],
            ]);
            rec += n;
        }
        let n_rec = rec as usize;
        let mut h_t = budget.pinned::<i32>(0, t.len());
        h_t.copy_from_slice(&t);
        let mut t_dev = budget.device::<i32>(0, t.len());
        let mut f64s = budget.device::<f64>(0, RECORD_F64_FIELDS * n_rec);
        let mut i32s = budget.device::<i32>(0, RECORD_I32_FIELDS * n_rec);
        drop(
            mmd_records(
                &stream,
                (n_shell, n_prim),
                &d_shells,
                (n_pairs, n_rec),
                h_t,
                &mut t_dev,
                &mut f64s,
                &mut i32s,
            )
            .expect("the records")
            .sync()
            .unwrap(),
        );
        classes.push(((la, lb), n_rec, f64s, pairs));
    }

    // The aux shells' records: centre, exponent and weight; and each
    // shell's record range, first spherical function, atom and momentum.
    let fields = FB_THREE_CENTER_AUX_FIELDS as usize;
    let n_aux_rec: usize = aux.shells().iter().map(|s| s.nprimitives() as usize).sum();
    let mut h_aux = vec![0.0; fields * n_aux_rec];
    let aux_atom = shell_atoms(aux);
    let mut aux_shells = Vec::new();
    let mut r = 0;
    for (s, shell) in aux.shells().iter().enumerate() {
        let c = shell.center();
        let first = r as i32;
        for p in shell.primitives() {
            let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
            for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                h_aux[f * n_aux_rec + r] = v;
            }
            r += 1;
        }
        let off = aux.ao_offset_sphe(s as u32) as i32;
        aux_shells.push((first, r as i32, off, aux_atom[s], shell.angular_momentum()));
    }
    let d_aux = up(&h_aux);
    let d_gamma = up(gamma);

    // Both kernels, each centre's terms apart.
    let n_atom = basis.natoms() as usize;
    let (n_ao, n_aux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let step = n_atom as i32;
    let side = 9 * n_atom;
    let mut out = [
        budget.device::<f64>(0, side * side),
        budget.device::<f64>(0, side * side * side),
    ];
    for o in &mut out {
        stream.zero(o).unwrap();
    }
    let cell_fields = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
    for ((la, lb), n_rec, records, pairs) in &classes {
        for lp in 0..=FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM {
            let of_l: Vec<_> = aux_shells.iter().filter(|s| s.4 == lp).collect();
            let n_cell = pairs.len() * of_l.len();
            if n_cell == 0 {
                continue;
            }
            let mut cells = vec![0; cell_fields * n_cell];
            for (k, (pair, shell)) in pairs
                .iter()
                .flat_map(|p| of_l.iter().map(move |s| (p, s)))
                .enumerate()
            {
                let fields = [
                    pair[0],
                    pair[1],
                    shell.0,
                    shell.1,
                    pair[2],
                    pair[3],
                    shell.2,
                    pair[4],
                    pair[5] + step,
                    shell.3 + 2 * step,
                ];
                for (f, v) in fields.into_iter().enumerate() {
                    cells[f * n_cell + k] = v;
                }
            }
            let l = (*la, *lb, lp);
            let dims = (n_ao, n_aux, 3 * n_atom);
            let [h, t] = &mut out;
            for order in [2, 3] {
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                let mut d_cells = budget.device::<i32>(0, cells.len());
                let pending = if order == 2 {
                    three_center_hessian_class(
                        &stream,
                        l,
                        *n_rec,
                        records,
                        n_aux_rec,
                        &d_aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        dims,
                        &d_gamma,
                        h,
                    )
                } else {
                    three_center_cubic_class(
                        &stream,
                        l,
                        *n_rec,
                        records,
                        n_aux_rec,
                        &d_aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        dims,
                        &d_gamma,
                        t,
                    )
                };
                drop(pending.expect("the launch").sync().unwrap());
            }
        }
    }
    let n = 3 * n_atom;
    let [h, t] = out;
    [(h, 2), (t, 3)].map(|(o, order)| {
        let host = budget.pinned::<f64>(0, o.len());
        let split = stream.download(host, &o).unwrap().sync().unwrap().to_vec();
        (0..n.pow(order))
            .map(|i| {
                (0..3usize.pow(order))
                    .map(|r| {
                        let at = (0..order).fold(0, |acc, d| {
                            let role = (r / 3usize.pow(order - 1 - d)) % 3;
                            let idx = (i / n.pow(order - 1 - d)) % n;
                            acc * 3 * n + role * n + idx
                        });
                        split[at].abs()
                    })
                    .fold(0.0_f64, f64::max)
            })
            .collect()
    })
}

/// The worst of `a` against `b` in units of each element's bar in `bars`:
/// that ratio, and the element's difference and bar.
fn against(a: &[f64], b: &[f64], bars: &[f64]) -> (f64, f64, f64) {
    (a.iter().zip(b).zip(bars))
        .map(|((x, y), &bar)| ((x - y).abs() / bar, (x - y).abs(), bar))
        .fold((0.0, 0.0, 0.0), |w, v| if v.0 > w.0 { v } else { w })
}

/// `len` seeded numbers in ±½.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// `D = 2 C Cᵀ` of `c`, `n × o`.
fn density(c: &[f64], n: usize, o: usize) -> Vec<f64> {
    let mut d = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            d[i + n * j] = 2.0 * (0..o).map(|k| c[i + n * k] * c[j + n * k]).sum::<f64>();
        }
    }
    d
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    least: (usize, usize),
    n_occ: usize,
    /// The orbitals C, `n_ao × n_occ`.
    orbitals: Vec<f64>,
    /// The pairs c of Γ, seeded, `n_aux × n_occ × n_occ`.
    pairs: Vec<f64>,
    /// Whether the probe makes the cubic calls beside the Hessian's.
    cubic: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
}

#[derive(Clone, Copy)]
struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), s.least, budget);
        lock_eri_and_gpu0(budget);
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn run(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        out.staging = Some(
            held.gpu(0)
                .stream()
                .upload(&mut out.metric, staging)?
                .sync()?,
        );
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }
}

/// What the probe leaves on the host.
#[derive(Clone, Default)]
struct Terms {
    /// `EriManager::hessian`'s explicit pass, Coulomb's and exchange's
    /// parts apart, `(3 n_atom)²` each.
    hessian: [Vec<f64>; 2],
    /// The cubic split, its two parts, with the Hessian beside it; then
    /// fused, `(3 n_atom)³` each.
    cubic: [Vec<f64>; 2],
    beside: Vec<f64>,
    fused: Vec<f64>,
    /// Seconds of one cubic call and of one Hessian call.
    seconds: (f64, f64),
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    /// C and D on gpu0, each with its staging.
    c_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    terms: Terms,
}

#[derive(Clone, Copy)]
struct Probe;

/// The probe's scratch: the Hessian's at one pair, the cubic's past it.
fn pasts(s: &Shared) -> [(usize, usize); 2] {
    let n_atom = s.basis.natoms() as usize;
    let h = EriManager::hessian_scratch(&s.dims, n_atom, 1, (0, 0));
    [h, EriManager::cubic_scratch(&s.dims, n_atom, 1, h)]
}

/// `data` up into `to` through its staging, of its length, waited on.
fn up(
    gpu: &GpuResources,
    (to, staging): &mut (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    data: &[f64],
) -> Status {
    let mut h = staging.take().expect("the staging is home");
    h.copy_from_slice(data);
    *staging = Some(gpu.stream().upload(to, h)?.sync()?);
    Ok(())
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, o) = (s.dims.n_ao, s.n_occ);
        let [_, end] = pasts(s);
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c_dev: staged(n * o),
            d_dev: staged(n * n),
            terms: Terms::default(),
        })
    }

    fn run(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q, o) = (dims.n_ao, dims.n_aux, s.n_occ);
        let n3 = 3 * s.basis.natoms() as usize;
        let eri = &view.read(EriS).manager;
        let [h_end, _] = pasts(s);
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut c_scratch = ResidentScratch::new(scratch, h_end);

        up(held.gpu(0), &mut out.c_dev, &s.orbitals)?;
        up(held.gpu(0), &mut out.d_dev, &density(&s.orbitals, n, o))?;
        let (cp, dp) = (part(&out.c_dev.0, 0, n * o), part(&out.d_dev.0, 0, n * n));
        let c = &s.pairs;
        let d: Vec<f64> = (0..q)
            .map(|p| 2.0 * (0..o).map(|i| c[p + q * (i + o * i)]).sum::<f64>())
            .collect();
        let coulomb = [(&d[..], dp)];
        let store = (&c[..], cp, cp, -1.0);
        let terms = &mut out.terms;

        // The Hessian's explicit pass, its two parts apart.
        let start = std::time::Instant::now();
        let [hj, hk] = &mut terms.hessian;
        *hj = vec![0.0; n3 * n3];
        *hk = vec![0.0; n3 * n3];
        eri.hessian(
            dims,
            b,
            held,
            &mut h_scratch,
            &coulomb,
            store,
            HessianInto {
                three_center: hj,
                exchange: Some(hk),
                gradient: None,
                cross: None,
                localized: None,
            },
        )?;
        terms.seconds.1 = start.elapsed().as_secs_f64();
        if !s.cubic {
            return Ok(());
        }

        // The cubic split with the Hessian beside it, then fused with the
        // same scratch.
        let start = std::time::Instant::now();
        let [tj, tk] = &mut terms.cubic;
        *tj = vec![0.0; n3 * n3 * n3];
        *tk = vec![0.0; n3 * n3 * n3];
        terms.beside = vec![0.0; n3 * n3];
        eri.cubic(
            dims,
            b,
            held,
            &mut c_scratch,
            &coulomb,
            store,
            CubicInto {
                three_center: tj,
                exchange: Some(tk),
                hessian: Some(&mut terms.beside),
            },
        )?;
        terms.fused = vec![0.0; n3 * n3 * n3];
        eri.cubic(
            dims,
            b,
            held,
            &mut c_scratch,
            &coulomb,
            store,
            CubicInto {
                three_center: &mut terms.fused,
                exchange: None,
                hessian: None,
            },
        )?;
        terms.seconds.0 = start.elapsed().as_secs_f64() / 2.0;
        Ok(())
    }
}

/// The plan at `m` with Γ at `orbitals` and `pairs`, the cubic calls with
/// `cubic`: the probe's terms.
fn plan(case: &Case, m: &Molecule, (orbitals, pairs): (&[f64], &[f64]), cubic: bool) -> Terms {
    let (basis, aux) = bases(m, case.sets);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.n_occ;
    let least = EriManager::three_center_least(&dims, &aux, (o, o), 1, 1);
    let bus = Arc::new(Run {
        ledger: Ledger::new(
            Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
            Backing::Real,
            vec![0],
            false,
        ),
        locks: Locks::new(&[0]),
        shared: Shared {
            metric: metric(&aux),
            basis,
            aux,
            dims,
            least,
            n_occ: o,
            orbitals: orbitals.to_vec(),
            pairs: pairs.to_vec(),
            cubic,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.output(Probe).terms.clone()
}

fn largest(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// The test's name, its reference's file.
const TEST: &str = "cubic_explicit_device";

/// What the references are taken at: the step, the seed, and as the
/// directions the coordinate of each case, the water's then the ZnH2's.
fn taken() -> fd::Taken {
    fd::Taken {
        h: H,
        seed: SEED,
        directions: [water().z as u64, zinc_hydride().z as u64],
    }
}

/// A case's seeded Γ (module docs): the orbitals C, `n_ao × n_occ`, and
/// the pairs c, `n_aux × n_occ × n_occ`, symmetric in their two occupied
/// indices.
fn seeds(case: &Case) -> (Vec<f64>, Vec<f64>) {
    let (basis, aux) = bases(&case.molecule, case.sets);
    let (n, q, o) = (
        basis.nao_sphe() as usize,
        aux.nao_sphe() as usize,
        case.n_occ,
    );
    let mut pairs = seeded(SEED + 1, q * o * o);
    for i in 0..o {
        for j in 0..i {
            for p in 0..q {
                pairs[p + q * (j + o * i)] = pairs[p + q * (i + o * j)];
            }
        }
    }
    (seeded(SEED, n * o), pairs)
}

/// The generator: for each case, the explicit pass at the undisplaced
/// geometry (the guard's value), then at the same Γ its central difference
/// along z at h and its third difference at a, each `(3 n_atom)²`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let mut cases = BTreeMap::new();
    for (key, case) in [("water", water()), ("zinc_hydride", zinc_hydride())] {
        let m = &case.molecule;
        let (orbitals, pairs) = seeds(&case);
        let gamma = (&orbitals[..], &pairs[..]);
        let start = std::time::Instant::now();
        let at = plan(&case, m, gamma, false);
        let f: Vec<Vec<f64>> = [H, -H, A, -A, 2.0 * A, -2.0 * A]
            .iter()
            .map(|&delta| {
                let t = plan(&case, &displaced(m, case.z, delta), gamma, false);
                sum(&t.hessian[0], &t.hessian[1])
            })
            .collect();
        println!("{key}: {:.1} s", start.elapsed().as_secs_f64());
        let slice = f[0].len();
        let difference = vec![
            (0..slice)
                .map(|e| (f[0][e] - f[1][e]) / (2.0 * H))
                .collect(),
            (0..slice)
                .map(|e| (f[4][e] - 2.0 * f[2][e] + 2.0 * f[3][e] - f[5][e]) / (2.0 * A.powi(3)))
                .collect(),
        ];
        let value = sum(&at.hessian[0], &at.hessian[1]);
        cases.insert(key.to_owned(), fd::Case { value, difference });
    }
    fd::write(TEST, &taken(), &cases);
}

/// The case against its committed reference: the guard, slice z against
/// the difference, the symmetry, and the fused and split passes and the
/// Hessian beside.
fn check(case: &Case, key: &str) {
    let reference = fd::read(TEST, &taken(), key);
    let m = &case.molecule;
    let (basis, aux) = bases(m, case.sets);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q, o) = (dims.n_ao, dims.n_aux, case.n_occ);
    let n3 = 3 * m.atoms().len();
    let start = std::time::Instant::now();
    let (orbitals, pairs) = seeds(case);
    let t = plan(case, m, (&orbitals, &pairs), true);
    println!(
        "the plan: {:.1} s; one cubic call {:.2} s, one Hessian call {:.2} s",
        start.elapsed().as_secs_f64(),
        t.seconds.0,
        t.seconds.1,
    );
    let root_n = ((n * n * q) as f64).sqrt();
    println!("n_ao {n}, n_aux {q}, n_occ {o}, √N {root_n:.0}");

    let hessian = sum(&t.hessian[0], &t.hessian[1]);
    let cubic = sum(&t.cubic[0], &t.cubic[1]);
    let big = largest(&cubic);
    assert!(big > 0.0, "the tensor is not empty");

    // One evaluation's rounding at each element, `ε √N κ_e t_e`, t_e the
    // largest centres' term reaching it at the pass's Γ (module docs).
    let start = std::time::Instant::now();
    let [reach_h, reach_t] = centres(&basis, &aux, &gamma(&pairs, &orbitals, (n, q, o)));
    let kl: Vec<f64> = (0..=FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM)
        .map(kappa)
        .collect();
    let unit = f64::EPSILON * root_n;
    let atom = |x: usize| x / 3;
    let round_h: Vec<f64> = (0..n3 * n3)
        .map(|e| {
            let atoms = [atom(e / n3), atom(e % n3)];
            unit * growth_at(&basis, &aux, &kl, &atoms) * reach_h[e]
        })
        .collect();
    let round_t: Vec<f64> = (0..n3 * n3 * n3)
        .map(|e| {
            let atoms = [atom(e / (n3 * n3)), atom(e / n3 % n3), atom(e % n3)];
            unit * growth_at(&basis, &aux, &kl, &atoms) * reach_t[e]
        })
        .collect();
    println!(
        "the centres' terms: {:.1} s; largest {:.3e} (Hessian), {:.3e} (cubic), against max \
         |H| {:.3e}, max |T| {big:.3e}",
        start.elapsed().as_secs_f64(),
        largest(&reach_h),
        largest(&reach_t),
        largest(&hessian),
    );
    let said = |what: &str, (ratio, off, bar): (f64, f64, f64)| {
        println!("{what}: {ratio:.2e} of its bar, {off:.2e} at a bar of {bar:.2e}");
        assert!(ratio <= 1.0, "{what}: {off:e} over its bar {bar:e}");
    };

    // Each check's two evaluations' roundings.
    let bar_h: Vec<f64> = round_h.iter().map(|r| 2.0 * r).collect();
    let bar_t: Vec<f64> = round_t.iter().map(|r| 2.0 * r).collect();

    // The guard: the explicit pass at the undisplaced geometry.
    let moved = against(&hessian, &reference.value, &bar_h);
    println!(
        "the guard moved by {:.2e} of its bar, {:.2e} at a bar of {:.2e}",
        moved.0, moved.1, moved.2
    );
    assert!(
        moved.0 <= 1.0,
        "the differenced quantity moved by {:e} (bar {:e}) since the reference was taken: write \
         it again with `{}`",
        moved.1,
        moved.2,
        fd::command(TEST)
    );

    // The Hessian beside the cubic, and the fused pass against the split.
    said("the Hessian beside", against(&t.beside, &hessian, &bar_h));
    said("fused against split", against(&t.fused, &cubic, &bar_t));

    // Symmetric under every permutation of its indices: an element and
    // its permutations have the same atoms and centres' terms, so one bar.
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    let mut asymmetry = (0.0_f64, 0.0, 0.0);
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let e = at(x, y, z);
                for w in [
                    at(y, x, z),
                    at(x, z, y),
                    at(z, y, x),
                    at(y, z, x),
                    at(z, x, y),
                ] {
                    let off = (cubic[e] - cubic[w]).abs();
                    if off / bar_t[e] > asymmetry.0 {
                        asymmetry = (off / bar_t[e], off, bar_t[e]);
                    }
                }
            }
        }
    }
    said("the asymmetry", asymmetry);

    // Slice z against the difference along z, each element at twice the
    // sum of the truncation, the difference's rounding at the Hessian's
    // element and the tensor's at its own.
    let (fd_z, third) = (&reference.difference[0], &reference.difference[1]);
    let truncation = H * H * largest(third) / 6.0;
    let first = case.z * n3 * n3;
    let slice = &cubic[first..first + n3 * n3];
    let bar_slice: Vec<f64> = (0..n3 * n3)
        .map(|e| 2.0 * (truncation + round_h[e] / H + round_t[first + e]))
        .collect();
    // The elements the check holds: those over ten times their bar.
    let held = (0..n3 * n3)
        .filter(|&e| slice[e].abs() > 10.0 * bar_slice[e])
        .count();
    let widest = |on_one: bool| {
        (0..n3 * n3)
            .filter(|&e| (atom(e / n3) == atom(e % n3)) == on_one)
            .map(|e| bar_slice[e])
            .fold(0.0_f64, f64::max)
    };
    println!(
        "slice {} max {:.3e}: truncation {truncation:.2e} at max|f'''| {:.3e}; widest bar \
         {:.2e} where the Hessian's indices share an atom, {:.2e} elsewhere; {held} of {} \
         elements over ten times their bar",
        case.z,
        largest(slice),
        largest(third),
        widest(true),
        widest(false),
        n3 * n3,
    );
    said("the slice", against(slice, fd_z, &bar_slice));
    assert!(
        held > 0,
        "no element of the slice is over ten times its bar"
    );
}

/// The water: the slice against the difference of the explicit pass, the
/// symmetry, and the fused and split passes.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_cubic_matches_the_difference_of_the_explicit_pass() {
    check(&water(), "water");
}

/// ZnH2, its d and f orbital shells and aux shells through i: the same.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zinc_hydrides_cubic_matches_the_difference_of_the_explicit_pass() {
    check(&zinc_hydride(), "zinc_hydride");
}
