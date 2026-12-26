//! What the crate's binaries share: a molecule's bra and aux records on
//! GPU 0 as the derivative pass forms them, the screen's kept pairs, and
//! a launch's cells cut into sub-cells (`share`, `pass_two`); and the fit's
//! product cut along k ([`product`]).

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its buffers on the plain heap and waits on the stream: it is not a step's body"
)]

pub mod product;

use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Budget, DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources};
use fb_integrals::df_eri::{ClassDim, EriDims, for_each_pair};
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_FIELDS,
    FB_THREE_CENTER_GRADIENT_CELL_TARGET, RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at,
    bra_at, centre_at, ket_at, mmd_records, rank_at, rec_begin_at, record_bound, shells_len,
    tables_len,
};

/// `[eri] schwarz_threshold`'s default (`fb-steps`' `eri/options.rs`).
pub const THRESHOLD: f64 = 1e-12;
/// The cell fields, and the sub-cells a launch is cut toward.
pub const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
const TARGET: usize = FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize;
const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;

/// The factor carrying a pair's Cartesian bound to its spherical functions
/// (`fb-integrals`' `records.rs` `spherical_factor`, private there).
fn spherical_factor(c: &ClassDim) -> f64 {
    let row_sum = |l: i32| {
        let h = SolidHarmonics::new(l);
        (0..h.nsph())
            .map(|m| h.column(m).iter().map(|t| t.c.abs()).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let largest = |l: i32| {
        let h = SolidHarmonics::new(l);
        (0..h.nsph())
            .flat_map(|m| h.column(m).iter().map(|t| t.c.abs()).collect::<Vec<_>>())
            .fold(0.0, f64::max)
    };
    row_sum(c.la) * largest(c.lb)
}

/// A device buffer of `len`, refused when the ledger handed out less.
pub fn device<T: fb_core_gpu::budget::Plain>(b: &Budget<'_>, len: usize) -> Result<DeviceBuf<T>> {
    let buf = b.device::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!(
            "no room for {len} elements on GPU 0"
        )));
    }
    Ok(buf)
}

/// A pinned buffer of `len`, refused likewise.
pub fn pinned<T: fb_core_gpu::budget::Plain>(b: &Budget<'_>, len: usize) -> Result<PinnedBuf<T>> {
    let buf = b.pinned::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!("no room for {len} pinned elements")));
    }
    Ok(buf)
}

/// The bra records of every class and the screen's kept pairs, each
/// `[rec0, rec1, off_a, off_b, atom_a, atom_b]`.
pub struct Bra {
    pub rec_f: Vec<DeviceBuf<f64>>,
    pub kept: Vec<Vec<[i32; 6]>>,
}

pub fn bra_records(
    gpu: &GpuResources,
    b: &Budget<'_>,
    basis: &BasisSet,
    d: &EriDims,
) -> Result<Bra> {
    let s = gpu.stream();
    let (n_shell, n_prim) = (d.n_shell, d.n_prim);
    let mut h_shells = pinned::<f64>(b, shells_len(n_shell, n_prim))?;
    let mut prim = 0;
    for (k, shell) in basis.shells().iter().enumerate() {
        for p in shell.primitives() {
            h_shells[prim] = p.exponent;
            h_shells[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        let c = shell.center();
        for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
            h_shells[centre_at(n_shell, n_prim, axis) + k] = x;
        }
    }
    let mut shells = device::<f64>(b, h_shells.len())?;
    drop(s.upload(&mut shells, h_shells)?.sync()?);

    // Each class's tables (`records.rs`' `pair_tables`): prim_begin,
    // Cartesian AO offsets and per-momentum ranks, then its pairs.
    let mut rank = vec![0i32; n_shell];
    let mut of_l = [0i32; 8];
    for (k, shell) in basis.shells().iter().enumerate() {
        let l = shell.angular_momentum().unsigned_abs() as usize;
        rank[k] = of_l[l];
        of_l[l] += 1;
    }
    let mut tables: Vec<PinnedBuf<i32>> = Vec::new();
    for c in &d.classes {
        let mut t = pinned::<i32>(b, tables_len(n_shell, c.n_pair))?;
        let mut p = 0;
        t[0] = 0;
        for (k, shell) in basis.shells().iter().enumerate() {
            p += shell.nprimitives() as i32;
            t[k + 1] = p;
            t[ao_offset_at(n_shell) + k] = basis.ao_offset_cart(k as u32) as i32;
            t[rank_at(n_shell) + k] = rank[k];
        }
        t[rec_begin_at(n_shell)] = 0;
        tables.push(t);
    }
    let atom_of = {
        let mut a = vec![0i32; n_shell];
        for atom in 0..basis.natoms() {
            let first = basis.atom_shell_offset(atom) as usize;
            let count = basis.atom_shell_count(atom) as usize;
            a[first..first + count].fill(atom as i32);
        }
        a
    };
    let class_of = |la, lb| {
        (d.classes.iter())
            .position(|c| (c.la, c.lb) == (la, lb))
            .unwrap()
    };
    let mut filled = vec![0usize; d.classes.len()];
    let mut records = vec![0i32; d.classes.len()];
    // Every pair: class, record range, offsets, atoms; screened below.
    let mut pairs: Vec<Vec<[i32; 6]>> = d.classes.iter().map(|_| Vec::new()).collect();
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = class_of(la, lb);
        let (k, n) = (filled[c], d.classes[c].n_pair);
        let t = &mut tables[c];
        let r0 = records[c];
        records[c] += (basis.shells()[bra as usize].nprimitives()
            * basis.shells()[ket as usize].nprimitives()) as i32;
        t[rec_begin_at(n_shell) + k + 1] = records[c];
        t[bra_at(n_shell, n) + k] = bra as i32;
        t[ket_at(n_shell, n) + k] = ket as i32;
        pairs[c].push([
            r0,
            records[c],
            basis.ao_offset_sphe(bra) as i32,
            basis.ao_offset_sphe(ket) as i32,
            atom_of[bra as usize],
            atom_of[ket as usize],
        ]);
        filled[c] += 1;
    });

    let mut rec_f = Vec::new();
    let mut kept = Vec::new();
    for (c, (t, class)) in tables.into_iter().zip(&d.classes).enumerate() {
        let mut t_dev = device::<i32>(b, t.len())?;
        let mut f = device::<f64>(b, RECORD_F64_FIELDS * class.n_rec)?;
        let mut i = device::<i32>(b, RECORD_I32_FIELDS * class.n_rec)?;
        drop(
            mmd_records(
                s,
                (n_shell, n_prim),
                &shells,
                (class.n_pair, class.n_rec),
                t,
                &mut t_dev,
                &mut f,
                &mut i,
            )?
            .sync()?,
        );
        let mut bound = device::<f64>(b, class.n_rec)?;
        record_bound(s, (class.la, class.lb), class.n_rec, &f, &mut bound)?;
        let h = s.download(pinned::<f64>(b, class.n_rec)?, &bound)?.sync()?;
        let factor = spherical_factor(class);
        kept.push(
            (pairs[c].iter())
                .filter(|p| {
                    let sum: f64 = h[p[0] as usize..p[1] as usize].iter().sum();
                    let sph = sum * factor;
                    sph.is_nan() || sph >= THRESHOLD
                })
                .copied()
                .collect::<Vec<_>>(),
        );
        rec_f.push(f);
    }
    Ok(Bra { rec_f, kept })
}

/// The aux records (`builder.rs`' `upload_aux`), each shell's record
/// prefix, first spherical function and atom.
pub struct Aux {
    pub dev: DeviceBuf<f64>,
    pub rec: Vec<i32>,
    pub sph: Vec<i32>,
    pub atom: Vec<i32>,
}

pub fn aux_records(gpu: &GpuResources, b: &Budget<'_>, aux: &BasisSet, d: &EriDims) -> Result<Aux> {
    let n = d.n_aux_prim;
    let mut h = pinned::<f64>(b, AUX_FIELDS * n)?;
    let (mut rec, mut sph, mut atom) = (vec![0i32], Vec::new(), vec![0i32; aux.shells().len()]);
    let mut r = 0;
    for (s, shell) in aux.shells().iter().enumerate() {
        let c = shell.center();
        for p in shell.primitives() {
            let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
            for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                h[f * n + r] = v;
            }
            r += 1;
        }
        rec.push(r as i32);
        sph.push(aux.ao_offset_sphe(s as u32) as i32);
    }
    for a in 0..aux.natoms() {
        let first = aux.atom_shell_offset(a) as usize;
        let count = aux.atom_shell_count(a) as usize;
        atom[first..first + count].fill(a as i32);
    }
    let mut dev = device::<f64>(b, h.len())?;
    drop(gpu.stream().upload(&mut dev, h)?.sync()?);
    Ok(Aux {
        dev,
        rec,
        sph,
        atom,
    })
}

/// A class's kept `pairs` against the aux shells `shells` (of one
/// momentum), field-major, cut into sub-cells at the launcher's target
/// (`split.rs`), each shell's spherical offset less `p0`, its batch's
/// first function: `(n_cell, cells)`.
pub fn cells(pairs: &[[i32; 6]], aux: &Aux, shells: &[usize], p0: i32) -> (usize, Vec<i32>) {
    let n_bra = |p: &[i32; 6]| (p[1] - p[0]) as usize;
    let n_aux = |s: usize| (aux.rec[s + 1] - aux.rec[s]) as usize;
    let work =
        pairs.iter().map(n_bra).sum::<usize>() * shells.iter().map(|&s| n_aux(s)).sum::<usize>();
    let w = work.div_ceil(TARGET).max(1);
    let near = |r: (i32, i32), k: usize, i: usize| {
        let n = (r.1 - r.0) as usize;
        (r.0 + (n * i / k) as i32, r.0 + (n * (i + 1) / k) as i32)
    };
    let mut rows: Vec<[i32; CELL_FIELDS]> = Vec::new();
    for p in pairs {
        for &s in shells {
            let (nb, na) = (n_bra(p), n_aux(s));
            let (k_a, k_b) = if nb * na <= w {
                (1, 1)
            } else {
                let k_a = (nb * na).div_ceil(w).min(na);
                (k_a, (nb * na.div_ceil(k_a)).div_ceil(w).min(nb))
            };
            for i in 0..k_b {
                let br = near((p[0], p[1]), k_b, i);
                for j in 0..k_a {
                    let ar = near((aux.rec[s], aux.rec[s + 1]), k_a, j);
                    rows.push([
                        br.0,
                        br.1,
                        ar.0,
                        ar.1,
                        p[2],
                        p[3],
                        aux.sph[s] - p0,
                        p[4],
                        p[5],
                        aux.atom[s],
                    ]);
                }
            }
        }
    }
    let n = rows.len();
    let mut out = vec![0i32; CELL_FIELDS * n];
    for (k, row) in rows.iter().enumerate() {
        for (f, v) in row.iter().enumerate() {
            out[f * n + k] = *v;
        }
    }
    (n, out)
}

/// `into[i]` uniform in [-1, 1), a pure function of `seed` and `i`, drawn on
/// `threads` threads.
pub fn seed(seed: u64, into: &mut [f64], threads: usize) {
    let each = into.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (t, chunk) in into.chunks_mut(each).enumerate() {
            scope.spawn(move || {
                for (i, x) in chunk.iter_mut().enumerate() {
                    let mut z = seed
                        .wrapping_add(((t * each + i) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    *x = (z >> 11) as f64 * (2.0 / (1u64 << 53) as f64) - 1.0;
                }
            });
        }
    });
}
