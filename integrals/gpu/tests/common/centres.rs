//! The kernels' centres' terms (#2835): a probe of `ssd2eri3` and
//! `ssd3eri3` through `fb_integrals_sys` that sends each centre's terms to
//! an atom of its own, so a test reads off the largest term an element's
//! atomic adds carry before translational invariance cancels them, and the
//! seeded Γ of the DF-RHF form it is launched at. `cubic_explicit_device`
//! bounds each element's rounding with it; `fb-steps`' `cubic_device` reads
//! the centres' terms' ratio to the tensor off it.

#![allow(
    dead_code,
    reason = "each crate's test binary reads its own part of the centres' terms"
)]
#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own probe and host arrays; it reads its results back, the harness waits"
)]

use fb_basis::BasisSet;
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at,
    bra_at, centre_at, check_library, ket_at, mmd_records, rank_at, rec_begin_at, shells_len,
    tables_len, three_center_cubic_class, three_center_hessian_class,
};

/// One order's probe at a Γ: for each element of the `(3 n_atom)ⁿ`
/// result, the largest of the `3ⁿ` centres' terms it is the sum of, and
/// the element itself, their sum.
pub struct Centres {
    pub largest: Vec<f64>,
    pub sum: Vec<f64>,
}

/// A seeded Γ's factors: the orbitals C, `n × o`, from `seed`, and the
/// pairs c, `q × o × o`, from `seed + 1`, symmetric in their two occupied
/// indices, each entry in ±½.
pub fn seeded_factors(seed: u64, (n, q, o): (usize, usize, usize)) -> (Vec<f64>, Vec<f64>) {
    let mut pairs = seeded(seed + 1, q * o * o);
    for i in 0..o {
        for j in 0..i {
            for p in 0..q {
                pairs[p + q * (j + o * i)] = pairs[p + q * (i + o * j)];
            }
        }
    }
    (seeded(seed, n * o), pairs)
}

/// Γ as the pass forms it from `(c, C, d, D)`, `d = 2 Σ_i c_ii` and `D =
/// 2 C Cᵀ`, element
/// `(m, n, P)` at `(m n_ao + n) n_aux + P`, the kernels' layout: `d_P D_mn
/// + 2 s Σ_ij c_Pij C_mi C_nj` at s = −1.
pub fn gamma(c: &[f64], orbitals: &[f64], (n, q, o): (usize, usize, usize)) -> Vec<f64> {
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
/// explicit pass and of the cubic's at `gamma`, with the element. Each kernel
/// is launched as `fb-integrals`' `three_center_cubic.rs` launches it to
/// read its `t_T`: every class against the aux shells of each momentum, a
/// cell a shell pair against an aux shell, its ket's atom moved on by
/// `n_atom` and its aux shell's by `2 n_atom`, so each centre's terms land
/// apart in a `(9 n_atom)ⁿ` result. The cells are left whole, since a
/// centres' term is a sum over the cells whatever their cut. Then, for each
/// element of the `(3 n_atom)ⁿ` sum, the largest of the `3ⁿ` centres' terms
/// it is the sum of.
pub fn centres(basis: &BasisSet, aux: &BasisSet, gamma: &[f64]) -> [Centres; 2] {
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
                        (dims.0, dims.1, dims.2, 1),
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
        let terms = |i: usize| {
            (0..3usize.pow(order)).map(move |r| {
                (0..order).fold(0, |acc, d| {
                    let role = (r / 3usize.pow(order - 1 - d)) % 3;
                    let idx = (i / n.pow(order - 1 - d)) % n;
                    acc * 3 * n + role * n + idx
                })
            })
        };
        let elements = 0..n.pow(order);
        Centres {
            largest: (elements.clone())
                .map(|i| terms(i).map(|at| split[at].abs()).fold(0.0_f64, f64::max))
                .collect(),
            sum: elements
                .map(|i| terms(i).map(|at| split[at]).sum())
                .collect(),
        }
    })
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
pub fn density(c: &[f64], n: usize, o: usize) -> Vec<f64> {
    let mut d = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            d[i + n * j] = 2.0 * (0..o).map(|k| c[i + n * k] * c[j + n * k]).sum::<f64>();
        }
    }
    d
}
