//! The derivative pass's generation against its contraction (#4810): the
//! DF gradient's three-center kernels at a molecule's own shell pairs and
//! aux shells, on GPU 0.
//!
//! The inputs are the pass's own: the molecule's cc-pVDZ / cc-pVDZ-JKFIT
//! records formed on the device by `fb_integrals_sys::mmd_records`, the
//! pairs kept by the build's screen at `[eri] schwarz_threshold`'s default
//! (each record's bound summed over its pair, times the class's spherical
//! factor, as `fb-integrals`' `records.rs` screens), and each class's cells
//! its kept pairs against every aux shell of the momentum, cut into
//! sub-cells at the launcher's target as `split.rs` cuts them. Γ is one aux
//! batch holding every aux function, seeded uniform in [-1, 1), three
//! adjoints.
//!
//! First a sweep: today's kernel at one adjoint over every class the
//! molecule has, through the workspace's launcher, its time a synced call
//! (the cells' upload with it), so the three classes' share of the
//! kernels' time is read off. Then per class, in this process, each timed
//! over one synced launch after one warm-up launch through
//! `kernels/launch.h`'s entry (no upload): `one` at one adjoint, `one`
//! three times (an adjoint each), `d3` at three adjoints, `d3` at one,
//! `d6` (the tree's several-density kernel) at three, and `floor`, the
//! generation alone. Then the checks: each of `d3`'s and `d6`'s three
//! gradients against `one`'s at that adjoint, and `floor` against `one`
//! at an adjoint of ones, each to 1e-12 of the largest element.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/derivative_pass_share/target/release/share [xyz]'
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its buffers on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part_mut, write_address};
use fb_integrals::df_eri::{ClassDim, EriDims, for_each_pair};
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_FIELDS,
    FB_THREE_CENTER_GRADIENT_CELL_TARGET, RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at,
    bra_at, centre_at, ket_at, mmd_records, rank_at, rec_begin_at, record_bound, shells_len,
    tables_len, three_center_gradient_class,
};
use std::path::PathBuf;
use std::time::Instant;

unsafe extern "C" {
    fn dps_launch_112(
        stream: *mut std::ffi::c_void,
        form: i32,
        n_cell: i32,
        n_bra_rec: i32,
        n_aux_rec: i32,
        n_ao: i32,
        n_aux: i32,
        n_atom: i32,
        n_dens: i32,
        bra: *const f64,
        aux: *const f64,
        cells: *const i32,
        gamma: *const f64,
        g: *mut f64,
    ) -> i32;
    fn dps_launch_113(
        stream: *mut std::ffi::c_void,
        form: i32,
        n_cell: i32,
        n_bra_rec: i32,
        n_aux_rec: i32,
        n_ao: i32,
        n_aux: i32,
        n_atom: i32,
        n_dens: i32,
        bra: *const f64,
        aux: *const f64,
        cells: *const i32,
        gamma: *const f64,
        g: *mut f64,
    ) -> i32;
    fn dps_launch_122(
        stream: *mut std::ffi::c_void,
        form: i32,
        n_cell: i32,
        n_bra_rec: i32,
        n_aux_rec: i32,
        n_ao: i32,
        n_aux: i32,
        n_atom: i32,
        n_dens: i32,
        bra: *const f64,
        aux: *const f64,
        cells: *const i32,
        gamma: *const f64,
        g: *mut f64,
    ) -> i32;
}

/// The issue's bar: the same terms summed in another order, about 1e4
/// terms an element, relative to the largest element.
const BAR: f64 = 1e-12;
/// `[eri] schwarz_threshold`'s default (`fb-steps`' `eri/options.rs`).
const THRESHOLD: f64 = 1e-12;
/// The cell fields, and the sub-cells a launch is cut toward.
const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
const TARGET: usize = FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize;
const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
/// The three classes `(la, lb, lP)` that lead gly5's sweep, and the
/// adjoints `d3` contracts.
const CLASSES: [(i32, i32, i32); 3] = [(1, 1, 3), (1, 2, 2), (1, 1, 2)];
const K: usize = 3;

/// Uniform in [-1, 1): splitmix64.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `max |got − want| / max |want|`, printed with its bar; true within it.
fn compare(name: &str, got: &[f64], want: &[f64]) -> bool {
    let top = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let off = (got.iter().zip(want)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let err = off / top.max(f64::MIN_POSITIVE);
    let ok = err <= BAR && got.len() == want.len();
    println!(
        "compare {name}: {err:.3e} (bar {BAR:.0e}, max |want| {top:.3e}) {}",
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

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
fn device<T: fb_core_gpu::budget::Plain>(b: &Budget<'_>, len: usize) -> Result<DeviceBuf<T>> {
    let buf = b.device::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!(
            "no room for {len} elements on GPU 0"
        )));
    }
    Ok(buf)
}

/// A pinned buffer of `len`, refused likewise.
fn pinned<T: fb_core_gpu::budget::Plain>(b: &Budget<'_>, len: usize) -> Result<PinnedBuf<T>> {
    let buf = b.pinned::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!("no room for {len} pinned elements")));
    }
    Ok(buf)
}

/// The bra records of every class and the screen's kept pairs, each
/// `[rec0, rec1, off_a, off_b, atom_a, atom_b]`.
struct Bra {
    rec_f: Vec<DeviceBuf<f64>>,
    kept: Vec<Vec<[i32; 6]>>,
}

fn bra_records(gpu: &GpuResources, b: &Budget<'_>, basis: &BasisSet, d: &EriDims) -> Result<Bra> {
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
struct Aux {
    dev: DeviceBuf<f64>,
    rec: Vec<i32>,
    sph: Vec<i32>,
    atom: Vec<i32>,
}

fn aux_records(gpu: &GpuResources, b: &Budget<'_>, aux: &BasisSet, d: &EriDims) -> Result<Aux> {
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

/// Class `c`'s cells against the aux shells of `lp`, field-major, cut into
/// sub-cells at the launcher's target (`split.rs`): `(n_cell, cells)`.
fn cells(pairs: &[[i32; 6]], aux: &Aux, shells: &[usize]) -> (usize, Vec<i32>) {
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
                        aux.sph[s],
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

/// One synced call's host wall time, seconds.
fn timed(gpu: &GpuResources, call: impl FnOnce() -> Result<()>) -> Result<f64> {
    gpu.stream().sync()?;
    let start = Instant::now();
    call()?;
    gpu.stream().sync()?;
    Ok(start.elapsed().as_secs_f64())
}

fn main() -> Result<()> {
    fb_integrals_sys::check_library().map_err(Error::config)?;
    fb_core_gpu::check_library().map_err(Error::config)?;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let xyz = (std::env::args().nth(1).map(PathBuf::from))
        .unwrap_or_else(|| root.join("tests/data/gly5.xyz"));
    let m = fb_io::xyz::read_xyz(&xyz, 0, 1)?;
    let basis = fb_io::basis::resolve_basis("cc-pvdz")?
        .primitive_normalized()
        .place(&m)?;
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?
        .primitive_normalized()
        .place(&m)?;
    let d = EriDims::count(&basis, Some(&aux));
    let (n_ao, n_aux, n_atom) = (d.n_ao, d.n_aux, basis.natoms() as usize);
    println!(
        "molecule {}: {n_atom} atoms, {n_ao} AOs, {n_aux} aux functions, {} aux records",
        xyz.display(),
        d.n_aux_prim
    );

    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let b = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let s = gpu.stream();

    let bra = bra_records(&gpu, &b, &basis, &d)?;
    let ax = aux_records(&gpu, &b, &aux, &d)?;
    let slab = n_ao * n_ao * n_aux;
    let mut gamma = device::<f64>(&b, K * slab)?;
    let mut host = pinned::<f64>(&b, slab)?;
    let mut state = 0x4810_0000_u64;
    for k in 0..K {
        host.iter_mut().for_each(|x| *x = uniform(&mut state));
        host = s
            .upload(&mut part_mut(&mut gamma, k * slab, slab), host)?
            .sync()?;
    }
    let g_len = K * n_atom * 3;
    let mut g = device::<f64>(&b, g_len)?;
    let shells_of = |lp: i32| -> Vec<usize> {
        (0..aux.shells().len())
            .filter(|&s| aux.shells()[s].angular_momentum() == lp)
            .collect()
    };
    let mut most = 0;
    let lps: Vec<i32> = (0..=8).filter(|&l| !shells_of(l).is_empty()).collect();
    let all: Vec<_> = (d.classes.iter().enumerate())
        .flat_map(|(c, class)| lps.iter().map(move |&lp| (c, class.la, class.lb, lp)))
        .filter(|&(c, ..)| !bra.kept[c].is_empty())
        .map(|(c, la, lb, lp)| {
            let (n, cl) = cells(&bra.kept[c], &ax, &shells_of(lp));
            most = most.max(cl.len());
            (c, (la, lb, lp), n, cl)
        })
        .collect();
    let mut cells_dev = device::<i32>(&b, most)?;

    // The sweep: today's kernel at one adjoint, every class.
    println!(
        "\nsweep: today's ssgeri3 at one adjoint, the cells' upload included, synced, after a warm-up"
    );
    let mut total = 0.0;
    let mut sweep = Vec::new();
    for (c, cls, n_cell, cl) in &all {
        let class = &d.classes[*c];
        let mut h = pinned::<i32>(&b, cl.len())?;
        h.copy_from_slice(cl);
        let mut run = |h| -> Result<PinnedBuf<i32>> {
            three_center_gradient_class(
                s,
                *cls,
                class.n_rec,
                &bra.rec_f[*c],
                d.n_aux_prim,
                &ax.dev,
                *n_cell,
                h,
                &mut cells_dev,
                (n_ao, n_aux, n_atom, 1),
                &gamma,
                &mut g,
            )?
            .sync()
        };
        let h = run(h)?;
        let t0 = Instant::now();
        drop(run(h)?);
        s.sync()?;
        let t = t0.elapsed().as_secs_f64();
        total += t;
        sweep.push((*cls, *n_cell, t));
    }
    sweep.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (cls, n, t) in &sweep {
        println!("sweep {cls:?}: {n} cells, {:.3} ms", t * 1e3);
    }
    let three: f64 = (sweep.iter())
        .filter(|x| CLASSES.contains(&x.0))
        .map(|x| x.2)
        .sum();
    println!(
        "sweep total {:.3} ms over {} launches; the three classes {:.3} ms, {:.1} %",
        total * 1e3,
        sweep.len(),
        three * 1e3,
        100.0 * three / total
    );

    let mut ok = true;
    let raw = s.raw() as *mut std::ffi::c_void;
    for &cls in &CLASSES {
        let (c, _, n_cell, cl) = (all.iter())
            .find(|x| x.1 == cls)
            .expect("the class is the molecule's");
        let class = &d.classes[*c];
        let mut h = pinned::<i32>(&b, cl.len())?;
        h.copy_from_slice(cl);
        drop(
            s.upload(&mut part_mut(&mut cells_dev, 0, cl.len()), h)?
                .sync()?,
        );
        let entry = match cls {
            (1, 1, 3) => dps_launch_113,
            (1, 2, 2) => dps_launch_122,
            _ => dps_launch_112,
        };
        // form 0 one, 1 d3, 2 d6, 3 floor; adjoint `at` its first slab.
        let (rec, auxp, cellp) = (bra.rec_f[*c].as_ptr(), ax.dev.as_ptr(), cells_dev.as_ptr());
        let gam = gamma.as_ptr();
        let launch = |form: i32,
                      n_dens: usize,
                      at: usize,
                      out: usize,
                      g: &mut DeviceBuf<f64>|
         -> Result<()> {
            // SAFETY: the records, aux records and cells are the launcher's
            // field-major blocks at these counts, every cell's ranges,
            // offsets and atoms inside them, Γ's slabs `at..at + n_dens`
            // inside `gamma` and g's `out..out + n_dens` inside `g`; the
            // call only enqueues.
            let status = unsafe {
                entry(
                    raw,
                    form,
                    *n_cell as i32,
                    class.n_rec as i32,
                    d.n_aux_prim as i32,
                    n_ao as i32,
                    n_aux as i32,
                    n_atom as i32,
                    n_dens as i32,
                    rec,
                    auxp,
                    cellp,
                    gam.wrapping_add(at * slab),
                    write_address(g).wrapping_add(out * n_atom * 3),
                )
            };
            if status != 0 {
                return Err(Error::config(format!(
                    "{cls:?} form {form}: launch status {status}"
                )));
            }
            Ok(())
        };
        // A warm-up launch, g zeroed, then the timed one.
        let mut time =
            |run: &mut dyn FnMut(&mut DeviceBuf<f64>) -> Result<()>| -> Result<(f64, Vec<f64>)> {
                s.zero(&mut g)?;
                run(&mut g)?;
                s.zero(&mut g)?;
                let t = timed(&gpu, || run(&mut g))?;
                let host = s.download(pinned::<f64>(&b, g_len)?, &g)?.sync()?;
                Ok((t, host.to_vec()))
            };
        let (t_one, _) = time(&mut |g| launch(0, 1, 0, 0, g))?;
        let (t_one3, want) = time(&mut |g| (0..K).try_for_each(|k| launch(0, 1, k, k, g)))?;
        let (t_d3, got_d3) = time(&mut |g| launch(1, K, 0, 0, g))?;
        let (t_d3_1, _) = time(&mut |g| launch(1, 1, 0, 0, g))?;
        let (t_d6, got_d6) = time(&mut |g| launch(2, K, 0, 0, g))?;
        let (t_floor, got_floor) = time(&mut |g| launch(3, 1, 0, 0, g))?;
        println!(
            "\nclass {cls:?}: {n_cell} cells ({} kept pairs, {} records)",
            bra.kept[*c].len(),
            class.n_rec
        );
        println!(
            "time {cls:?} ms: one {:.3}, one x3 {:.3}, d3 at 3 {:.3}, d3 at 1 {:.3}, d6 at 3 {:.3}, floor {:.3}",
            t_one * 1e3,
            t_one3 * 1e3,
            t_d3 * 1e3,
            t_d3_1 * 1e3,
            t_d6 * 1e3,
            t_floor * 1e3
        );
        println!(
            "share {cls:?}: floor / one {:.3}, d3 / (one x3) {:.3}, d6 / (one x3) {:.3}",
            t_floor / t_one,
            t_d3 / t_one3,
            t_d6 / t_one3
        );
        let e = n_atom * 3;
        for k in 0..K {
            let w = &want[k * e..(k + 1) * e];
            ok &= compare(
                &format!("{cls:?} d3 adjoint {k}"),
                &got_d3[k * e..(k + 1) * e],
                w,
            );
            ok &= compare(
                &format!("{cls:?} d6 adjoint {k}"),
                &got_d6[k * e..(k + 1) * e],
                w,
            );
        }
        // `one` at an adjoint of ones: slab 0 set to 1, restored after.
        host.iter_mut().for_each(|x| *x = 1.0);
        host = s.upload(&mut part_mut(&mut gamma, 0, slab), host)?.sync()?;
        let (_, ones) = time(&mut |g| launch(0, 1, 0, 0, g))?;
        ok &= compare(
            &format!("{cls:?} floor at ones"),
            &got_floor[..e],
            &ones[..e],
        );
        let mut again = 0x4810_0000_u64;
        host.iter_mut().for_each(|x| *x = uniform(&mut again));
        host = s.upload(&mut part_mut(&mut gamma, 0, slab), host)?.sync()?;
    }
    println!(
        "\nacceptance: {}",
        if ok { "every compare ok" } else { "FAIL" }
    );
    if ok {
        Ok(())
    } else {
        Err(Error::config("a compare failed".to_owned()))
    }
}
