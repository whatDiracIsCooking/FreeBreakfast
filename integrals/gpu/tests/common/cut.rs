//! A launch's cells cut into sub-cells as the safe layer cuts them
//! (`docs/gpu_layer.md`, "Deep contractions", item 1; `df_eri/split.rs`,
//! which is the crate's own and not public): over a launch,
//! `W = max(1, ⌈Σ n_bra n_aux / T⌉)`, `T` the kernel's cell target; a cell
//! of at most `W` record products stays whole, any other has its aux
//! records cut into `k_a = min(n_aux, ⌈n_bra n_aux / W⌉)` near-equal
//! ranges, then its bra records into
//! `k_b = min(n_bra, ⌈n_bra ⌈n_aux / k_a⌉ / W⌉)`. The kernels add, so the
//! sub-cells sum to the cell, up to the order of the adds. The kernel tests
//! launch what the steps launch, and a deep contraction (Zn's) is not one
//! thread's serial loop over thousands of record products.

/// A record range, `[begin, end)`.
pub(crate) type Records = (i32, i32);

/// The sub-cells of a launch of `cells`, each a cell's bra and aux record
/// ranges, toward `target`: each as the index of its cell and its own bra
/// and aux ranges, a cell's sub-cells together tiling it.
pub(crate) fn cut(cells: &[(Records, Records)], target: i32) -> Vec<(usize, Records, Records)> {
    let len = |r: Records| (r.1 - r.0) as usize;
    let work: usize = cells.iter().map(|&(b, a)| len(b) * len(a)).sum();
    let w = work.div_ceil(target.max(1) as usize).max(1);
    let near_equal = |r: Records, k: usize, i: usize| {
        let at = |j: usize| r.0 + (len(r) * j / k) as i32;
        (at(i), at(i + 1))
    };
    let mut out = Vec::new();
    for (c, &(bra, aux)) in cells.iter().enumerate() {
        let (n_bra, n_aux) = (len(bra), len(aux));
        let x = n_bra * n_aux;
        let (k_a, k_b) = if x <= w {
            (1, 1)
        } else {
            let k_a = x.div_ceil(w).min(n_aux);
            (k_a, (n_bra * n_aux.div_ceil(k_a)).div_ceil(w).min(n_bra))
        };
        for i in 0..k_b {
            for j in 0..k_a {
                out.push((c, near_equal(bra, k_b, i), near_equal(aux, k_a, j)));
            }
        }
    }
    out
}
