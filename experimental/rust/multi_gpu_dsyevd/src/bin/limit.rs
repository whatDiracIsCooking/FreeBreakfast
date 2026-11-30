//! `dsyevd-limit`: the largest order the vendor's `dsyevd` with vectors
//! takes on device 0, by bisection on its workspace query.

use fb_multi_gpu_dsyevd::device::Gpu;

fn main() {
    let gpu = Gpu::new(0).expect("device 0");
    let (mut lo, mut hi) = (1usize, 1usize << 17);
    assert!(gpu.syevd_takes(lo) && !gpu.syevd_takes(hi));
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if gpu.syevd_takes(mid) {
            lo = mid
        } else {
            hi = mid
        }
    }
    println!("the vendor's dsyevd takes orders up to {lo}");
}
