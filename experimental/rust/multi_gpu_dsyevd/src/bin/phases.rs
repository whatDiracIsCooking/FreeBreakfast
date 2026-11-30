//! Where one GPU's `dsyevd` spends its time, and what the building blocks of
//! a multi-GPU one cost: `dsyevd-phases [n ...]` times, on device 0,
//! the vendor `dsyevd` with and without vectors, `dsytrd`, `dormtr` over all
//! and over half the columns, and the level-3 rates (`dgemm`, `dsyrk`,
//! `dpotrf`, `dtrsm`) a spectrum split is made of.

use std::time::Instant;

use fb_multi_gpu_dsyevd::device::{Gpu, Op, Result, Side};
use fb_multi_gpu_dsyevd::host::{Spectrum, symmetric};

fn timed(gpu: &Gpu, f: impl FnOnce() -> Result<()>) -> Result<f64> {
    gpu.sync()?;
    let t = Instant::now();
    f()?;
    gpu.sync()?;
    Ok(t.elapsed().as_secs_f64())
}

fn run(n: usize) -> Result<()> {
    let gpu = Gpu::new(0)?;
    let host = symmetric(n, Spectrum::Random, 1);
    let a0 = gpu.upload(&host)?;
    drop(host);
    let a0v = a0.square(n);
    let n3 = (n as f64).powi(3);
    let gf = |flops: f64, secs: f64| flops / secs / 1e9;

    let a = gpu.alloc(n * n)?;
    let av = a.square(n);
    let w = gpu.alloc(n)?;
    let wv = w.view(0, n, 1, n);

    // Warm the libraries up on a small problem, so no first-call cost is timed.
    let small = av.block(0, 0, 256, 256);
    gpu.copy(small, a0v.block(0, 0, 256, 256))?;
    gpu.syevd_lower(small, wv)?;

    gpu.copy(av, a0v)?;
    let t_vec = timed(&gpu, || gpu.syevd_lower(av, wv))?;
    gpu.copy(av, a0v)?;
    let t_val = timed(&gpu, || gpu.syevd_values_lower(av, wv))?;

    let d = gpu.alloc(n)?;
    let e = gpu.alloc(n)?;
    let tau = gpu.alloc(n)?;
    let (dv, ev, tv) = (d.view(0, n, 1, n), e.view(0, n, 1, n), tau.view(0, n, 1, n));
    gpu.copy(av, a0v)?;
    let t_trd = timed(&gpu, || gpu.sytrd_lower(av, dv, ev, tv))?;

    // Back-transform a full and a half set of columns (a copy of A stands in
    // for the tridiagonal eigenvectors: the cost does not depend on values).
    let c = gpu.alloc(n * n)?;
    let cv = c.square(n);
    gpu.copy(cv, a0v)?;
    let t_orm = timed(&gpu, || gpu.ormtr_left_lower(av, tv, cv))?;
    let half = cv.columns(0, n / 2);
    let t_orm_half = timed(&gpu, || gpu.ormtr_left_lower(av, tv, half))?;

    // Level-3 rates.
    let t_gemm = timed(&gpu, || gpu.gemm(1.0, Op::N, a0v, Op::N, a0v, 0.0, cv))?;
    let t_syrk = timed(&gpu, || gpu.syrk_lower(1.0, Op::T, a0v, 0.0, cv))?;
    // C = A^T A + n I is positive definite.
    gpu.copy(av, a0v)?;
    gpu.syrk_lower(1.0, Op::T, a0v, 0.0, cv)?;
    let t_potrf = timed(&gpu, || gpu.potrf_lower(cv))?;
    let t_trsm = timed(&gpu, || gpu.trsm_lower(Side::Right, Op::T, cv, av))?;

    println!("n = {n}");
    println!("  dsyevd, vectors      {t_vec:9.3} s");
    println!("  dsyevd, values only  {t_val:9.3} s");
    println!(
        "  dsytrd               {t_trd:9.3} s   {:7.1} GF/s",
        gf(4.0 / 3.0 * n3, t_trd)
    );
    println!(
        "  dormtr, n columns    {t_orm:9.3} s   {:7.1} GF/s",
        gf(2.0 * n3, t_orm)
    );
    println!("  dormtr, n/2 columns  {t_orm_half:9.3} s");
    println!(
        "  -> tridiagonal D&C   {:9.3} s   (dsyevd - dsytrd - dormtr)",
        t_vec - t_trd - t_orm
    );
    println!(
        "  dgemm  n^3           {t_gemm:9.3} s   {:7.1} GF/s",
        gf(2.0 * n3, t_gemm)
    );
    println!(
        "  dsyrk                {t_syrk:9.3} s   {:7.1} GF/s",
        gf(n3, t_syrk)
    );
    println!(
        "  dpotrf               {t_potrf:9.3} s   {:7.1} GF/s",
        gf(n3 / 3.0, t_potrf)
    );
    println!(
        "  dtrsm, n columns     {t_trsm:9.3} s   {:7.1} GF/s",
        gf(n3, t_trsm)
    );
    Ok(())
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("a matrix order"))
        .collect();
    let sizes = if sizes.is_empty() {
        vec![4096, 8192]
    } else {
        sizes
    };
    for n in sizes {
        if let Err(e) = run(n) {
            eprintln!("n = {n}: {e}");
            std::process::exit(1);
        }
    }
}
