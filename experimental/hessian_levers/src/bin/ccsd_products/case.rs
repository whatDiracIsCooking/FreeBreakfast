//! One coordinate's inputs at a molecule's sizes, seeded.

use fb_core::primitives::triangle_len;

use crate::today::pack;

/// The aux functions, the orbitals and their frozen and active occupied.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub q: usize,
    pub n: usize,
    pub f: usize,
    pub o: usize,
}

impl Sizes {
    pub fn n_occ(&self) -> usize {
        self.f + self.o
    }
    pub fn v(&self) -> usize {
        self.n - self.n_occ()
    }
    pub fn n2(&self) -> usize {
        self.n * self.n
    }
    /// The store's three rows' lengths.
    pub fn rows(&self) -> [usize; 3] {
        let (o, v) = (self.n_occ(), self.v());
        [triangle_len(o), v * o, triangle_len(v)]
    }
}

/// What the three products read: everything a coordinate's own but the
/// store, h, C, `Γ3_rel`, x and z.
pub struct Case {
    pub name: &'static str,
    pub sizes: Sizes,
    /// B in the MO store's `[oo, vo, vv]`.
    store: [Vec<f64>; 3],
    pub c: Vec<f64>,
    pub h: Vec<f64>,
    /// `T^x + V^x`, AO.
    pub t_x: Vec<f64>,
    /// U^x, column-major.
    pub u: Vec<f64>,
    /// B^[x] (or r^x), `(Q, p, r)` at `Q + q (p + n r)`.
    pub fixed: Vec<f64>,
    /// D^(x), row-major.
    pub d_x: Vec<f64>,
    /// S^(x) in aux rows.
    pub s_x: Vec<f64>,
    /// `Γ3_rel` in aux rows.
    pub g3_rel: Vec<f64>,
    /// `Γ3[X]` in aux rows, what Γ3z is added to.
    pub g3_beta: Vec<f64>,
    /// The frozen-active block, `f × o`.
    pub x: Vec<f64>,
    /// The Z-vector, `v × n_occ`.
    pub z: Vec<f64>,
}

/// `len` doubles in [−1, 1) by splitmix64, `fb_core::testing::Seeded`'s
/// recurrence, which a build without its test feature does not have.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// `rows` seeded squares, each symmetric.
fn symmetric(seed: u64, n: usize, rows: usize) -> Vec<f64> {
    let mut a = seeded(seed, rows * n * n);
    for a in a.chunks_exact_mut(n * n) {
        for p in 0..n {
            for r in 0..p {
                a[p * n + r] = a[r * n + p];
            }
        }
    }
    a
}

impl Case {
    pub fn new(name: &'static str, sizes: Sizes) -> Self {
        let Sizes { q, n, f, o } = sizes;
        let n2 = n * n;
        let b = symmetric(1, n, q);
        let mut store = sizes.rows().map(|len| vec![0.0; q * len]);
        for (r, row) in b.chunks_exact(n2).enumerate() {
            let [oo, vo, vv] = &mut store;
            pack(sizes.n_occ(), n, row, r, [oo, vo, vv]);
        }
        let by_row = symmetric(2, n, q);
        let mut fixed = vec![0.0; q * n2];
        for (pr, column) in fixed.chunks_exact_mut(q).enumerate() {
            for (aux, x) in column.iter_mut().enumerate() {
                *x = by_row[aux * n2 + pr];
            }
        }
        Self {
            name,
            sizes,
            store,
            c: seeded(3, n2),
            h: symmetric(4, n, 1),
            t_x: symmetric(5, n, 1),
            u: seeded(6, n2),
            fixed,
            d_x: symmetric(7, n, 1),
            s_x: symmetric(8, n, q),
            g3_rel: symmetric(9, n, q),
            g3_beta: symmetric(10, n, q),
            x: seeded(11, f * o),
            z: seeded(12, sizes.v() * sizes.n_occ()),
        }
    }

    pub fn store(&self) -> [&[f64]; 3] {
        [&self.store[0], &self.store[1], &self.store[2]]
    }
}

/// What one coordinate's three products leave.
pub struct Results {
    pub h_x: Vec<f64>,
    pub first: [Vec<f64>; 3],
    /// `Γ3_rel[X]`, Γ3z added.
    pub g3_beta: Vec<f64>,
    pub y: Vec<f64>,
    pub k_x: Vec<f64>,
}

impl Results {
    pub fn zeroed(case: &Case) -> Self {
        let s = case.sizes;
        Self {
            h_x: vec![0.0; s.n2()],
            first: s.rows().map(|len| vec![0.0; s.q * len]),
            g3_beta: case.g3_beta.clone(),
            y: vec![0.0; s.n2()],
            k_x: vec![0.0; s.n2()],
        }
    }
}
