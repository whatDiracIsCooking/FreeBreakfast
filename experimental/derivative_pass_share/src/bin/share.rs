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

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Ledger, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part_mut, write_address};
use fb_derivative_pass_share::{aux_records, bra_records, cells, device, pinned};
use fb_integrals::df_eri::EriDims;
use fb_integrals_sys::three_center_gradient_class;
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
            let (n, cl) = cells(&bra.kept[c], &ax, &shells_of(lp), 0);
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
        let (rec, auxp, cellp) = (
            bra.rec_f[*c].as_ptr().on(s),
            ax.dev.as_ptr().on(s),
            cells_dev.as_ptr().on(s),
        );
        let gam = gamma.as_ptr().on(s);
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
                    write_address(g, s).wrapping_add(out * n_atom * 3),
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
