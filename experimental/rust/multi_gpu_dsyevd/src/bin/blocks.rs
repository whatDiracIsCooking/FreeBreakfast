//! The unknowns a multi-GPU design turns on, measured: `dsyevd-blocks [n]`
//! times the vendor `dsyevd` on a matrix that is already tridiagonal, one
//! `dgemv` and one `dsymv` over the whole matrix (the memory-bound step of a
//! tridiagonalization), and a copy from device 1 to device 0, large and small.

use std::time::Instant;

use fb_multi_gpu_dsyevd::device::{Gpu, Op, Result, device_count};
use fb_multi_gpu_dsyevd::host::{Spectrum, symmetric};

fn timed(gpu: &Gpu, reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    gpu.sync()?;
    let t = Instant::now();
    for _ in 0..reps {
        f()?;
    }
    gpu.sync()?;
    Ok(t.elapsed().as_secs_f64() / reps as f64)
}

fn run(n: usize) -> Result<()> {
    let gpu = Gpu::new(0)?;
    let host = symmetric(n, Spectrum::Random, 1);
    let a0 = gpu.upload(&host)?;
    let a0v = a0.square(n);

    // A tridiagonal matrix stored dense: the diagonal and first off-diagonals
    // of the random one.
    let mut tri = vec![0.0f64; n * n];
    for j in 0..n {
        for i in j.saturating_sub(1)..(j + 2).min(n) {
            tri[j * n + i] = host[j * n + i];
        }
    }
    drop(host);
    let t = gpu.upload(&tri)?;
    drop(tri);
    let w = gpu.alloc(n)?;
    let wv = w.view(0, n, 1, n);
    let small = gpu.alloc(256 * 256)?;
    gpu.copy(small.square(256), a0v.block(0, 0, 256, 256))?;
    gpu.syevd_lower(small.square(256), wv)?;
    let t_tri = timed(&gpu, 1, || gpu.syevd_lower(t.square(n), wv))?;
    drop(t);

    let x = gpu.alloc(n)?;
    let y = gpu.alloc(n)?;
    let (xv, yv) = (x.view(0, n, 1, n), y.view(0, n, 1, n));
    gpu.copy(xv, a0v.columns(0, 1))?;
    let reps = 50;
    gpu.gemv(1.0, Op::N, a0v, xv, 0.0, yv)?;
    gpu.symv_lower(1.0, a0v, xv, 0.0, yv)?;
    let t_gemv_n = timed(&gpu, reps, || gpu.gemv(1.0, Op::N, a0v, xv, 0.0, yv))?;
    let t_gemv_t = timed(&gpu, reps, || gpu.gemv(1.0, Op::T, a0v, xv, 0.0, yv))?;
    let t_symv = timed(&gpu, reps, || gpu.symv_lower(1.0, a0v, xv, 0.0, yv))?;
    let gb = (n * n * 8) as f64 / 1e9;

    println!("n = {n}");
    println!("  dsyevd on a tridiagonal matrix  {t_tri:9.3} s");
    println!(
        "  dgemv N   {:8.3} ms   {:7.0} GB/s of the full square",
        t_gemv_n * 1e3,
        gb / t_gemv_n
    );
    println!(
        "  dgemv T   {:8.3} ms   {:7.0} GB/s of the full square",
        t_gemv_t * 1e3,
        gb / t_gemv_t
    );
    println!(
        "  dsymv     {:8.3} ms   {:7.0} GB/s of one triangle",
        t_symv * 1e3,
        gb / 2.0 / t_symv
    );

    if device_count()? >= 2 {
        let peer = a0.peer();
        let xpeer = x.peer();
        std::thread::scope(|s| {
            s.spawn(move || -> Result<()> {
                let g1 = Gpu::new(1)?;
                let b = g1.alloc(n * n)?;
                g1.pull(b.square(n), peer, 0)?;
                let t_big = timed(&g1, 3, || g1.pull(b.square(n), peer, 0))?;
                let v = b.view(0, n, 1, n);
                let t_small = timed(&g1, 200, || g1.pull(v, xpeer, 0))?;
                let mut hostv = vec![0.0f64; n];
                let t_host = timed(&g1, 200, || {
                    g1.read(v, &mut hostv)?;
                    g1.write(v, &hostv)
                })?;
                println!(
                    "  peer copy, n^2 doubles   {:8.3} s   {:6.1} GB/s",
                    t_big,
                    gb / t_big
                );
                println!("  peer copy, n doubles     {:8.1} us", t_small * 1e6);
                println!("  device->host->device, n  {:8.1} us", t_host * 1e6);
                Ok(())
            })
            .join()
            .unwrap()
        })?;
    }
    Ok(())
}

fn main() {
    let n = std::env::args()
        .nth(1)
        .map_or(8192, |s| s.parse().expect("a matrix order"));
    if let Err(e) = run(n) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
