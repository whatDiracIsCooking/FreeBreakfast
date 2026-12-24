//! The program under a cap (#6320) against the whole one, over fitted
//! integrals of a random B: at three caps, the least the program can be made
//! for among them, and in slabs down to one virtual orbital. The bytes that
//! it counts are under the cap, and the bits are the same on any threads.

use fb_core::primitives::lower_index;
use fb_dlpno_ic_mr_ccsd::execute::{
    Amplitudes, Arrays, Integrals, Operators, Program, Sizes, Timings,
};
use fb_dlpno_ic_mr_ccsd::plan::{Block, Class, Space, committed};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Of each array's norm.
const BAR: f64 = 1e-11;

struct Inputs {
    sizes: Sizes,
    electrons: usize,
    naux: usize,
    h: Vec<f64>,
    f_active: Vec<f64>,
    gamma: Vec<Vec<f64>>,
    /// `B[K, p, q]` over every orbital.
    b: Vec<f64>,
    amplitudes: Amplitudes,
}

fn random(rng: &mut XorShiftRng, count: usize, scale: f64) -> Vec<f64> {
    let mut one = || scale * rng.random_range(-1.0..1.0);
    (0..count).map(|_| one()).collect()
}

/// The mean of an array and of itself with each index moved to its `image`.
fn even(x: &[f64], image: impl Fn(usize) -> usize) -> Vec<f64> {
    let turned = (0..x.len()).map(|k| x[image(k)]);
    x.iter().zip(turned).map(|(x, y)| 0.5 * (x + y)).collect()
}

impl Inputs {
    fn new([core, active, virtuals]: [usize; 3], electrons: usize, naux: usize) -> Self {
        let sizes = Sizes {
            core,
            active,
            virtuals,
        };
        let n = sizes.total();
        let rng = &mut XorShiftRng::seed_from_u64(6320);
        let mut symmetric = |n: usize| even(&random(rng, n * n, 1.0), |k| k / n + n * (k % n));
        let (h, f_active, one) = (symmetric(n), symmetric(n), symmetric(active));
        // Of no state: the products of one symmetric matrix have the density
        // matrices' symmetries.
        let product = |rank: u32| -> Vec<f64> {
            let square = active * active;
            let pair = |k: usize, place: u32| one[k / square.pow(place) % square];
            (0..square.pow(rank))
                .map(|k| 0.3_f64.powi(rank as i32) * (0..rank).map(|x| pair(k, x)).product::<f64>())
                .collect()
        };
        let gamma = (1..=electrons.min(5) as u32).map(product).collect();
        let amplitudes = Class::ALL.into_iter().map(|class| {
            let t = random(rng, sizes.elements(class), 0.1);
            let axes: Vec<usize> = class
                .axes()
                .into_iter()
                .map(|x| x.map_or(2, |x| sizes.of(x)))
                .collect();
            let swapped = |k: usize| {
                let [p, q, r, _] = axes[..] else {
                    unreachable!("four axes")
                };
                let (i, j, a, b) = (k % p, k / p % q, k / (p * q) % r, k / (p * q * r));
                j + p * (i + q * (b + r * a))
            };
            let t = match class {
                Class::Sijrs | Class::Srs | Class::Sij => even(&t, swapped),
                _ => t,
            };
            (class, t)
        });
        let amplitudes = amplitudes.collect();
        let pairs: Vec<Vec<f64>> = (0..n * (n + 1) / 2)
            .map(|_| random(rng, naux, 0.3))
            .collect();
        let mut b = Vec::with_capacity(naux * n * n);
        for q in 0..n {
            for p in 0..n {
                b.extend_from_slice(&pairs[lower_index(p.max(q), p.min(q))]);
            }
        }
        Self {
            sizes,
            electrons,
            naux,
            h,
            f_active,
            gamma,
            b,
            amplitudes,
        }
    }

    fn fitted(&self) -> Integrals {
        let n = self.sizes.total();
        Integrals::fitted(self.naux, |[p, q]: [Space; 2]| {
            let mut out = Vec::new();
            for q in self.sizes.range(q) {
                let p = self.sizes.range(p);
                let column = self.naux * n * q;
                out.extend_from_slice(
                    &self.b[column + self.naux * p.start..column + self.naux * p.end],
                );
            }
            out
        })
    }

    /// Every `(pq|rs)`, summed here.
    fn whole(&self) -> Integrals {
        let columns: Vec<&[f64]> = self.b.chunks_exact(self.naux).collect();
        let mut g = Vec::with_capacity(columns.len() * columns.len());
        for right in &columns {
            for left in &columns {
                g.push(left.iter().zip(*right).map(|(x, y)| x * y).sum());
            }
        }
        Integrals::from_dense(self.sizes, &g)
    }

    fn run(&self, program: &Program, g: &Integrals) -> (Arrays, Timings, usize) {
        let operators = Operators {
            h: &self.h,
            f_active: &self.f_active,
            g,
            gamma: &self.gamma,
        };
        let fixed = program.fix(&operators).unwrap();
        let (arrays, timings) = program.timed(&fixed, &self.amplitudes).unwrap();
        (arrays, timings, fixed.peak())
    }

    fn capped(&self, block: &Block, bytes: usize) -> fb_core::error_handling::Result<Program> {
        Program::capped(block, self.sizes, self.electrons, self.naux, bytes)
    }

    /// The least cap, from what the program says it needs.
    fn least(&self, block: &Block) -> usize {
        let message = self.capped(block, 0).unwrap_err().message;
        let number = message.split(' ').find_map(|x| x.parse().ok());
        number.unwrap()
    }
}

fn norm(x: impl Iterator<Item = f64>) -> f64 {
    x.map(|x| x * x).sum::<f64>().sqrt()
}

fn worst(made: &Arrays, want: &Arrays) -> f64 {
    assert!(made.keys().eq(want.keys()));
    let miss = made.iter().map(|(name, x)| {
        let y = &want[name];
        assert_eq!(x.len(), y.len());
        let miss = norm(x.iter().zip(y).map(|(x, y)| x - y));
        let whole = norm(y.iter().copied());
        assert!(miss <= BAR * whole, "{name}: {miss:.1e} of {whole:.1e}");
        if whole > 0.0 { miss / whole } else { 0.0 }
    });
    miss.fold(0.0, f64::max)
}

fn on_threads<T: Send>(threads: usize, body: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
    pool.build().unwrap().install(body)
}

/// Each block that has amplitudes at three caps, from the least to more than
/// is wanted.
fn capped_is_whole(sizes: [usize; 3], electrons: usize, naux: usize) {
    let inputs = Inputs::new(sizes, electrons, naux);
    let plan = committed().unwrap();
    let (g, b) = (inputs.whole(), inputs.fitted());
    for (name, block) in [
        ("active", &plan.active),
        ("region_singles", &plan.region_singles),
        ("heff", &plan.heff),
    ] {
        let program = Program::new(block, inputs.sizes, electrons);
        let (want, ..) = inputs.run(&program, &g);
        println!("{sizes:?} {name}: whole {:?}", program.work());
        println!("  from B {:.1e}", worst(&inputs.run(&program, &b).0, &want));
        let least = inputs.least(block);
        assert!(inputs.capped(block, least - 1).is_err());
        let most = inputs.capped(block, usize::MAX / 2).unwrap().room().bytes;
        let between = least.midpoint(most);
        for cap in [least, between, most] {
            let program = inputs.capped(block, cap).unwrap();
            let room = program.room();
            assert!(room.bytes <= cap);
            assert_eq!(room.halved, name == "active" && sizes[2] == 40);
            let mut bits = Vec::new();
            for threads in [1, 4] {
                let (made, timings, fix) = on_threads(threads, || inputs.run(&program, &b));
                let miss = worst(&made, &want);
                println!(
                    "  {cap} bytes, {threads} threads: {miss:.1e}, {} and {} held, {room:?}",
                    fix, timings.peak
                );
                assert!(fix <= cap && timings.peak <= cap, "{timings:?}");
                bits.push(made);
            }
            assert!(same_bits(&bits[0], &bits[1]), "{name}");
        }
        for slab in [1, 4] {
            let program = inputs.capped(block, most).unwrap().with_slab(slab);
            assert_eq!(program.room().slab, slab);
            let (made, timings, _) = inputs.run(&program, &b);
            println!("  slabs of {slab}: {:.1e}", worst(&made, &want));
            assert!(timings.peak <= most);
        }
    }
}

fn same_bits(a: &Arrays, b: &Arrays) -> bool {
    let (a, b) = (a.values().flatten(), b.values().flatten());
    a.zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn two_active_orbitals() {
    capped_is_whole([3, 2, 9], 2, 40);
}

#[test]
fn four_active_orbitals() {
    capped_is_whole([2, 4, 7], 4, 40);
}

/// So few occupied orbitals that the four virtual labels go by B's halves.
#[test]
fn many_virtual_orbitals() {
    capped_is_whole([1, 2, 40], 2, 40);
}

/// [`LARGE`]: its integrals of four virtual labels alone are 4 GB.
const LARGE_CAP: usize = 4_000_000_000;
const LARGE: ([usize; 3], usize, usize) = ([10, 2, 150], 2, 1400);

#[test]
#[ignore = "a timing: 5 GB and a minute"]
fn a_region_of_ten_and_150() {
    let (sizes, electrons, naux) = LARGE;
    let inputs = Inputs::new(sizes, electrons, naux);
    let block = committed().unwrap().active;
    let program = inputs.capped(&block, LARGE_CAP).unwrap();
    println!("{:?}\n  fix {:?}", program.room(), program.fixed_work());
    println!("  an evaluation {:?}", program.work());
    println!("  {} numbers kept", program.fixed_elements());
    let g = inputs.fitted();
    let operators = Operators {
        h: &inputs.h,
        f_active: &inputs.f_active,
        g: &g,
        gamma: &inputs.gamma,
    };
    let start = std::time::Instant::now();
    let fixed = program.fix(&operators).unwrap();
    println!("  fix {:.2?}, {} bytes", start.elapsed(), fixed.peak());
    for _ in 0..2 {
        let (arrays, timings) = program.timed(&fixed, &inputs.amplitudes).unwrap();
        println!("  {timings:.2?}");
        assert!(timings.peak <= LARGE_CAP);
        assert!(arrays.values().flatten().all(|x| x.is_finite()));
    }
}
