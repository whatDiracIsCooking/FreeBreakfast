//! The executor (#6316) against `reference/plan.py`'s evaluation of the same
//! plan, whose arrays are committed: every block at made-up tensors of the
//! plan's symmetries, in small spaces and with each space empty. The same
//! bits at any number of threads, and what it says of tensors that are
//! missing.

use std::collections::BTreeMap;
use std::io::Read;

use fb_dlpno_ic_mr_ccsd::execute::{Amplitudes, Arrays, Integrals, Operators, Program, Sizes};
use fb_dlpno_ic_mr_ccsd::plan::{Block, Class, Plan, committed};
use fb_io::npy::parse_npy;
use flate2::read::GzDecoder;

/// Of each array's norm.
const BAR: f64 = 1e-11;

/// `reference/plan.py`'s `hashed`: a number in [-1, 1) for an element of the
/// tensor `key`, by the least index `least` among its images.
fn hashed(key: u64, least: usize) -> f64 {
    let z = (least as u64 + (key << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let z = (z ^ (z >> 31)) >> 11;
    z as f64 * 2.0_f64.powi(-52) - 1.0
}

/// The column-major index.
fn at(shape: &[usize], index: impl DoubleEndedIterator<Item = usize>) -> usize {
    index
        .rev()
        .zip(shape.iter().rev())
        .fold(0, |sum, (k, n)| sum * n + k)
}

/// The array of one tensor, `images` the orders of its axes that leave it.
fn tensor(key: u64, shape: &[usize], images: &[Vec<usize>], scale: f64) -> Vec<f64> {
    let mut index = vec![0; shape.len()];
    let mut out = Vec::with_capacity(shape.iter().product());
    for place in 0..shape.iter().product() {
        let mut rest: usize = place;
        for (k, n) in index.iter_mut().zip(shape) {
            (*k, rest) = (rest % n, rest / n);
        }
        let images = images
            .iter()
            .map(|image| at(shape, image.iter().map(|&k| index[k])));
        out.push(scale * hashed(key, images.min().unwrap_or(place)));
    }
    out
}

/// The same for a density matrix: its least image has its pairs in order.
fn gamma(rank: usize, na: usize) -> Vec<f64> {
    let square = na * na;
    let least = |place: usize| {
        [false, true].map(|turned| {
            let pair = |k: usize| {
                let x = place / square.pow(k as u32) % square;
                if turned { x / na + na * (x % na) } else { x }
            };
            let mut pairs: Vec<usize> = (0..rank).map(pair).collect();
            pairs.sort_unstable();
            pairs.iter().fold(0, |sum, x| sum * square + x)
        })
    };
    let scale = 0.2_f64.powi(rank as i32 - 1);
    (0..square.pow(rank as u32))
        .map(|place| {
            let [a, b] = least(place);
            scale * hashed(10 + rank as u64, a.min(b))
        })
        .collect()
}

struct Inputs {
    sizes: Sizes,
    electrons: usize,
    h: Vec<f64>,
    f_active: Vec<f64>,
    g: Integrals,
    gamma: Vec<Vec<f64>>,
    amplitudes: Amplitudes,
}

impl Inputs {
    fn new([core, active, virtuals]: [usize; 3], electrons: usize) -> Self {
        let sizes = Sizes {
            core,
            active,
            virtuals,
        };
        let n = sizes.total();
        let turned = [vec![0, 1], vec![1, 0]];
        let eight: Vec<Vec<usize>> = [[0, 1, 2, 3], [2, 3, 0, 1]]
            .into_iter()
            .flat_map(|[p, q, r, s]| [[p, q, r, s], [q, p, r, s], [p, q, s, r], [q, p, s, r]])
            .map(Vec::from)
            .collect();
        let amplitudes = Class::ALL.into_iter().zip(20..).map(|(class, key)| {
            let length = |x: Option<_>| x.map_or(2, |x| sizes.of(x));
            let shape: Vec<usize> = class.axes().into_iter().map(length).collect();
            let images = match class {
                Class::Sijrs | Class::Srs | Class::Sij => vec![vec![0, 1, 2, 3], vec![1, 0, 3, 2]],
                _ => Vec::new(),
            };
            (class, tensor(key, &shape, &images, 0.1))
        });
        Self {
            sizes,
            electrons,
            h: tensor(1, &[n, n], &turned, 1.0),
            f_active: tensor(2, &[n, n], &turned, 1.0),
            g: Integrals::from_dense(sizes, &tensor(3, &[n; 4], &eight, 1.0)),
            gamma: (1..=electrons.min(5)).map(|x| gamma(x, active)).collect(),
            amplitudes: amplitudes.collect(),
        }
    }

    fn operators(&self) -> Operators<'_> {
        Operators {
            h: &self.h,
            f_active: &self.f_active,
            g: &self.g,
            gamma: &self.gamma,
        }
    }

    fn run(&self, block: &Block) -> Arrays {
        let program = Program::new(block, self.sizes, self.electrons);
        let fixed = program.fix(&self.operators()).unwrap();
        program.evaluate(&fixed, &self.amplitudes).unwrap()
    }

    /// The committed arrays, one after another.
    fn golden(&self) -> Vec<f64> {
        let Sizes {
            core,
            active,
            virtuals,
        } = self.sizes;
        let name = format!("{core}_{active}_{virtuals}_{}.npy.gz", self.electrons);
        let path = format!(
            "{}/reference/data/execute/{name}",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut bytes = Vec::new();
        GzDecoder::new(std::fs::File::open(path).unwrap())
            .read_to_end(&mut bytes)
            .unwrap();
        parse_npy(&bytes).unwrap().data
    }
}

fn blocks(plan: &Plan) -> [(&'static str, &Block); 5] {
    [
        ("active", &plan.active),
        ("region_singles", &plan.region_singles),
        ("first_order", &plan.first_order),
        ("heff", &plan.heff),
        ("metric", &plan.metric),
    ]
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Every array of every block is the committed one, by its own norm.
fn compare(sizes: [usize; 3], electrons: usize) {
    let inputs = Inputs::new(sizes, electrons);
    let golden = inputs.golden();
    let mut rest = &golden[..];
    let mut worst: BTreeMap<&str, f64> = BTreeMap::new();
    for (block, equations) in blocks(&committed().unwrap()) {
        for (name, made) in inputs.run(equations) {
            let want;
            (want, rest) = rest.split_at(made.len());
            let miss: Vec<f64> = made.iter().zip(want).map(|(x, y)| x - y).collect();
            let (miss, whole) = (norm(&miss), norm(want));
            assert!(
                miss <= BAR * whole,
                "{block} {name}: {miss:.1e} of {whole:.1e}"
            );
            let relative = if whole > 0.0 { miss / whole } else { 0.0 };
            let worst = worst.entry(block).or_default();
            *worst = worst.max(relative);
        }
    }
    assert!(rest.is_empty(), "{} numbers more in the file", rest.len());
    let worst: Vec<_> = worst.iter().map(|(k, x)| format!("{k} {x:.1e}")).collect();
    println!("{sizes:?}, {electrons} electrons: {}", worst.join(", "));
}

fn on_threads<T: Send>(threads: usize, body: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
    pool.build().unwrap().install(body)
}

/// The bits of `active`'s arrays at these sizes, on 1 and on 4 threads, and
/// where the time went.
fn one_evaluation(sizes: [usize; 3]) {
    let inputs = Inputs::new(sizes, 4);
    let program = Program::new(&committed().unwrap().active, inputs.sizes, 4);
    println!(
        "{sizes:?}: made once a CI vector {:?}",
        program.fixed_work()
    );
    println!("  {} numbers kept", program.fixed_elements());
    println!("  an evaluation {:?}", program.work());
    let made = [1, 4].map(|threads| {
        on_threads(threads, || {
            let start = std::time::Instant::now();
            let fixed = program.fix(&inputs.operators()).unwrap();
            println!("  {threads} threads: fix {:.2?}", start.elapsed());
            let (_, first) = program.timed(&fixed, &inputs.amplitudes).unwrap();
            let (arrays, second) = program.timed(&fixed, &inputs.amplitudes).unwrap();
            println!("    {first:.2?}\n    {second:.2?}");
            arrays
        })
    });
    same_bits(&made[0], &made[1]);
}

fn same_bits(a: &Arrays, b: &Arrays) {
    assert!(a.keys().eq(b.keys()));
    for (name, a) in a {
        let same = a
            .iter()
            .zip(&b[name])
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same, "{name}: not the same bits");
    }
}

/// Large enough that one node's sum is made in pieces.
#[test]
fn a_region_of_nine_and_31() {
    one_evaluation([9, 4, 31]);
}

#[test]
#[ignore = "a timing: 4 GB and half a minute"]
fn a_region_of_nine_and_69() {
    one_evaluation([9, 4, 69]);
}

#[test]
fn every_block_has_the_same_bits_on_any_threads() {
    let inputs = Inputs::new([2, 4, 3], 4);
    for (_, block) in blocks(&committed().unwrap()) {
        let [a, b] = [1, 4].map(|threads| on_threads(threads, || inputs.run(block)));
        same_bits(&a, &b);
    }
}

/// The products are a fraction of the plan's own 53,973, and the
/// multiplications of its 2.12e11 (`notes/execute.md`, "Fewer products").
#[test]
fn the_program_is_smaller_than_the_plan() {
    let sizes = Sizes {
        core: 9,
        active: 4,
        virtuals: 69,
    };
    let work = Program::new(&committed().unwrap().active, sizes, 4).work();
    assert!(work.products < 22_000, "{work:?}");
    assert!(work.multiplications < 65_000_000_000, "{work:?}");
}

#[test]
fn a_tensor_that_is_missing_or_not_of_its_size_is_named() {
    let mut inputs = Inputs::new([3, 2, 4], 2);
    let program = Program::new(&committed().unwrap().active, inputs.sizes, 2);
    let fixed = program.fix(&inputs.operators()).unwrap();
    let short = program.fix(&Operators {
        h: &inputs.h[1..],
        ..inputs.operators()
    });
    assert!(short.unwrap_err().message.starts_with("H on"));
    let no_gamma = program.fix(&Operators {
        gamma: &inputs.gamma[..1],
        ..inputs.operators()
    });
    assert!(no_gamma.unwrap_err().message.starts_with("Gamma(2) on"));
    let no_g = program.fix(&Operators {
        g: &Integrals::default(),
        ..inputs.operators()
    });
    assert!(no_g.unwrap_err().message.starts_with("G on"));
    inputs.amplitudes.remove(&Class::Srsi);
    let missing = program.evaluate(&fixed, &inputs.amplitudes);
    assert!(missing.unwrap_err().message.contains("Srsi"));
}

#[test]
fn two_active_orbitals() {
    compare([3, 2, 4], 2);
}

#[test]
fn four_active_orbitals() {
    compare([2, 4, 3], 4);
}

/// The one that has Γ5.
#[test]
fn four_active_orbitals_and_six_electrons() {
    compare([2, 4, 3], 6);
}

#[test]
fn no_core_orbital() {
    compare([0, 2, 4], 2);
}

#[test]
fn no_virtual_orbital() {
    compare([3, 2, 0], 2);
}

#[test]
fn no_active_orbital() {
    compare([3, 0, 4], 0);
}
