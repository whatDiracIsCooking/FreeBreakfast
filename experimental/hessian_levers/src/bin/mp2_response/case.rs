//! A batch's inputs at a molecule's sizes, seeded.

/// The aux functions, the active occupied and the virtual orbitals.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub q: usize,
    pub o: usize,
    pub v: usize,
}

impl Sizes {
    /// `B_ia`, and each perturbation's `B̃^x` and Γ^x.
    pub fn whole(self) -> usize {
        self.q * self.o * self.v
    }
    /// One orbital's `B_i`.
    pub fn run(self) -> usize {
        self.q * self.v
    }
    pub fn tile(self) -> usize {
        self.v * self.v
    }
    /// One orbital's row of tiles.
    pub fn slab(self) -> usize {
        self.o * self.tile()
    }
    /// A perturbation's P_ij and P_ab.
    pub fn shares(self) -> usize {
        self.o * self.o + self.tile()
    }
}

/// What the response phase reads for `k` perturbations, as
/// `ResponsePhase::run_share` takes it.
pub struct Case {
    pub sizes: Sizes,
    pub k: usize,
    /// `B_Q,ia` at `Q + q (a + v i)`.
    pub b: Vec<f64>,
    /// `k` of `B̃^x`, each as `b`.
    pub bx: Vec<f64>,
    /// The active occupied energies, then the virtual ones.
    pub eps: Vec<f64>,
    /// `k` of F̃^x's occupied blocks, then `k` of its virtual ones, each
    /// symmetric.
    pub fock: Vec<f64>,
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

fn symmetric(seed: u64, n: usize, k: usize) -> Vec<f64> {
    let mut a = seeded(seed, k * n * n);
    for a in a.chunks_exact_mut(n * n) {
        for c in 0..n {
            for r in 0..c {
                a[c + n * r] = a[r + n * c];
            }
        }
    }
    a
}

impl Case {
    pub fn new(sizes: Sizes, k: usize) -> Self {
        let Sizes { o, v, .. } = sizes;
        // Gaps from 0.5 Ha up, unevenly spaced.
        let mut eps: Vec<f64> = (0..o)
            .map(|i| -1.3 + (i as f64 + 0.5).sqrt() / (o as f64).sqrt())
            .collect();
        eps.extend((0..v).map(|a| 0.2 + 3.0 * (a as f64 / v as f64).powf(1.3)));
        let mut fock = symmetric(3, o, k);
        fock.extend(symmetric(4, v, k));
        Self {
            sizes,
            k,
            b: seeded(1, sizes.whole()),
            bx: seeded(2, k * sizes.whole()),
            eps,
            fock,
        }
    }
}

/// A batch's Γ^x, P^x_ij and P^x_ab, `k` of each.
#[derive(Clone, Default)]
pub struct Results {
    pub gamma: Vec<f64>,
    pub p_ij: Vec<f64>,
    pub p_ab: Vec<f64>,
}

impl Results {
    pub fn zeroed(s: Sizes, k: usize) -> Self {
        Self {
            gamma: vec![0.0; k * s.whole()],
            p_ij: vec![0.0; k * s.o * s.o],
            p_ab: vec![0.0; k * s.tile()],
        }
    }
}
