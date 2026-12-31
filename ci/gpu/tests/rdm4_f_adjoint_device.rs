//! `fb_ci::rdm::rdm4_f_adjoint` on GPU 0 (tier 4), dm4f's bar onto the CI
//! vector's and f_tu's (`docs/caspt2_gradient.md`, "The adjoint's
//! operands"), against `rdm4_f` itself by differences along seeded random
//! directions, tiled against one tile, folded against the full walk, and
//! its refusals.
//!
//! The bars, by analysis. Along a direction `⟨dm4f̄, dm4f⟩` is a polynomial
//! of degree 3 in the step, quadratic in the vector and linear in f, so
//! the five-point stencil is exact at any step and at a step of 1 divides
//! no rounding up: the quotient's rounding is under 1e-10 of
//! `Σ |bar| |difference|`, the size the summed roundoff scales with
//! (`docs/caspt2_gradient.md`, "The bars"). Tiles of one against one tile,
//! 1e-13 of the largest element: the same products summed across tiles in
//! another grouping (`docs/nevpt2_gradient.md`, "The bars"). Folded against
//! the full walk, 1e-10 of the largest element, `rdm3_adjoint`'s folded
//! bar in `tests/rdm3_device.rs`.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod oracles;

use fb_ci::rdm::{
    Parity, Rdm4FInputs, rdm3_adjoint_scratch_len, rdm4_f, rdm4_f_adjoint,
    rdm4_f_adjoint_scratch_len, rdm4_f_scratch_len,
};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::{max_abs, triangle_len};
use fb_core::stencil::FIRST_5;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Budget, Kind, Layout as Scratch, Ledger};
use fb_core_gpu::device::{GpuResources, part_mut};
use fb_core_gpu::testing::{download, upload};
use oracles::space::{RAS_SPACES, Ras};

/// The spaces the checks run on, (n, N_α, N_β): a closed shell and two
/// doublets.
const SPACES: [(usize, usize, usize); 3] = [(4, 2, 2), (4, 2, 1), (5, 3, 2)];

/// The point a check runs at: the sets, over a RAS space's when it holds
/// one, the vector with its declared parity, f and dm4f's bar.
struct Point {
    alpha: StringSet,
    beta: StringSet,
    ras: Option<Ras>,
    c: Vec<f64>,
    parity: Parity,
    f: Vec<f64>,
    bar: Vec<f64>,
}

impl Point {
    /// CAS(`na + nb`, `n`) at a seeded random unit vector of swap parity
    /// `parity`'s, when it declares one, symmetric f and bar.
    fn new(n: usize, na: usize, nb: usize, parity: Parity, rng: &mut Seeded) -> Self {
        let alpha = StringSet::new(n, na).unwrap();
        let beta = StringSet::new(n, nb).unwrap();
        let c = vector(alpha.count(), beta.count(), parity, rng);
        let (f, bar) = (rng.symmetric(n), rng.uniform(n.pow(6)));
        Self {
            alpha,
            beta,
            ras: None,
            c,
            parity,
            f,
            bar,
        }
    }

    /// `rdm4_f_adjoint_scratch_len` at a tile of `width`.
    fn scratch(&self, width: usize) -> usize {
        rdm4_f_adjoint_scratch_len(self.alpha.n_orbitals(), self.c.len(), width)
    }
}

/// A random unit vector over `m_a × m_b` determinants, of swap parity
/// `parity`'s when it declares one.
fn vector(m_a: usize, m_b: usize, parity: Parity, rng: &mut Seeded) -> Vec<f64> {
    let u = rng.uniform(m_a * m_b);
    let mirror = |k: usize| u[(k % m_a) * m_a + k / m_a];
    let mut c: Vec<f64> = (0..u.len())
        .map(|k| match parity {
            Parity::Even => u[k] + mirror(k),
            Parity::Odd => u[k] - mirror(k),
            Parity::None => u[k],
        })
        .collect();
    let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
    c.iter_mut().for_each(|x| *x /= norm);
    c
}

/// `max |a − b|` over `max |b|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    max_abs_diff(a, b) / max_abs(b)
}

/// The ledger's budget on GPU 0, the library checked.
fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    fb_core_gpu::testing::ledger(&[0]).unwrap()
}

/// `call` over `at`'s two string sets on GPU 0, the α set's with its RAS
/// space's tables when it has one.
fn over<T>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    at: &Point,
    call: impl FnOnce(&DeviceStringSet, &DeviceStringSet) -> T,
) -> T {
    let (stream, alpha, beta) = (gpu.stream(), &at.alpha, &at.beta);
    let mut layout = Scratch::new();
    let [span_a, span_b] = [alpha, beta].map(|set| layout.span(DeviceStringSet::staging_len(set)));
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut dev_a = DeviceStringSet::new(lease.device(0, span_a), alpha);
    let mut dev_b = DeviceStringSet::new(lease.device(0, span_b), beta);
    let staging = |set| budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    let pending = match &at.ras {
        Some(ras) => {
            let spaces = (&ras.space, &ras.extended);
            dev_a.upload_space(stream, alpha, spaces, staging(alpha))
        }
        None => dev_a.upload(stream, alpha, staging(alpha)),
    };
    drop(pending.unwrap().sync().unwrap());
    let pending = dev_b.upload(stream, beta, staging(beta));
    drop(pending.unwrap().sync().unwrap());
    call(&dev_a, &dev_b)
}

/// `rdm4_f` over `at`'s sets of `c` and `f` in one tile, every determinant
/// walked.
fn forward(budget: &Budget<'_>, gpu: &GpuResources, at: &Point, c: &[f64], f: &[f64]) -> Vec<f64> {
    let (n, stream) = (at.alpha.n_orbitals(), gpu.stream());
    let len = rdm4_f_scratch_len(n, c.len(), c.len(), Parity::None);
    over(budget, gpu, at, |alpha, beta| {
        let cd = upload(budget, 0, stream, c).unwrap();
        let fd = upload(budget, 0, stream, f).unwrap();
        let mut dm4f = budget.device::<f64>(0, n.pow(6));
        let mut work = budget.device::<f64>(0, len);
        let of = (&cd, Parity::None);
        let tiles = rdm4_f(gpu, (alpha, beta), of, &fd, &mut dm4f, &mut work);
        assert_eq!(tiles.map_err(|e| e.kind), Ok(1));
        download(budget, 0, stream, &dm4f).unwrap()
    })
}

/// One adjoint: the tile count, or the refusal, and the vector's bar and
/// f's as they are after it.
struct Bars {
    tiles: Result<usize, ErrorKind>,
    c: Vec<f64>,
    f: Vec<f64>,
}

/// `rdm4_f_adjoint` at `at`, at a scratch of `scratch` doubles, onto
/// outputs that hold `start` in every element.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    at: &Point,
    scratch: usize,
    start: f64,
) -> Bars {
    let stream = gpu.stream();
    over(budget, gpu, at, |alpha, beta| {
        let [c, f, bar] = [&at.c, &at.f, &at.bar].map(|x| upload(budget, 0, stream, x).unwrap());
        let [mut c_bar, mut f_bar] = [at.c.len(), at.f.len()]
            .map(|len| upload(budget, 0, stream, &vec![start; len]).unwrap());
        let mut work = budget.device::<f64>(0, scratch.max(1));
        stream.fill(&mut work, 0xff).unwrap();
        let mut work = part_mut(&mut work, 0, scratch);
        let inputs = Rdm4FInputs {
            alpha,
            beta,
            vector: &c,
            parity: at.parity,
            f: &f,
        };
        let tiles = rdm4_f_adjoint(gpu, &inputs, &bar, &mut c_bar, &mut f_bar, &mut work)
            .map_err(|e| e.kind);
        Bars {
            tiles,
            c: download(budget, 0, stream, &c_bar).unwrap(),
            f: download(budget, 0, stream, &f_bar).unwrap(),
        }
    })
}

/// Check (a): at a seeded random unit vector, symmetric f and bar,
/// `⟨c̄, dc⟩ + ⟨f̄, df⟩` against the five-point difference of
/// `⟨dm4f̄, rdm4_f(c + s dc, f + s df)⟩`, along dc alone, along a symmetric
/// df alone and along both at once: within 1e-10 of
/// `Σ |dm4f̄| |d dm4f / ds|`. f̄ equals its transpose to the bit.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm4_f_adjoint_is_the_five_point_difference_of_rdm4_f() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in SPACES {
        let mut rng = Seeded::splitmix64(7235 + (n * 100 + na * 10 + nb) as u64);
        let at = Point::new(n, na, nb, Parity::None, &mut rng);
        let dc = vector(at.alpha.count(), at.beta.count(), Parity::None, &mut rng);
        let df = rng.symmetric(n);
        let bars = adjoint(&budget, &gpu, &at, at.scratch(at.c.len()), 0.0);
        let what = format!("n {n}, ({na}, {nb})");
        assert_eq!(bars.tiles, Ok(1), "{what}");
        for (p, q) in (0..n).flat_map(|p| (0..p).map(move |q| (p, q))) {
            let (x, y) = (bars.f[p * n + q], bars.f[q * n + p]);
            assert_eq!(x.to_bits(), y.to_bits(), "{what}: f̄[{p}, {q}]");
        }
        let along = |bar: &[f64], d: &[f64]| bar.iter().zip(d).map(|(b, d)| b * d).sum::<f64>();
        for (which, by_c, by_f) in [("dc", 1.0, 0.0), ("df", 0.0, 1.0), ("both", 1.0, 1.0)] {
            let slope = FIRST_5.accumulate(1.0, |k| {
                let moved = |x: &[f64], d: &[f64], by: f64| -> Vec<f64> {
                    let s = f64::from(k) * by;
                    x.iter().zip(d).map(|(x, d)| x + s * d).collect()
                };
                let (c, f) = (moved(&at.c, &dc, by_c), moved(&at.f, &df, by_f));
                forward(&budget, &gpu, &at, &c, &f)
            });
            let want = along(&at.bar, &slope);
            let scale: f64 = at.bar.iter().zip(&slope).map(|(b, d)| (b * d).abs()).sum();
            let got = by_c * along(&bars.c, &dc) + by_f * along(&bars.f, &df);
            let err = (got - want).abs() / scale;
            println!("{what} along {which}: {got:e} against {want:e}, {err:e} of {scale:e}");
            assert!(
                err < 1e-10,
                "{what} along {which}: {got:e} against {want:e}, {err:e} of {scale:e}"
            );
        }
    }
}

/// In tiles of one determinant against one tile: c̄ and f̄ within 1e-13 of
/// the one tile's largest elements. The least scratch's shared region is at
/// f̄'s length where that is the larger, so the narrow one asks
/// `trans_rdm3_adjoint`'s length just under a tile of two and the count
/// says one determinant a tile.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm4_f_adjoint_in_tiles_of_one_matches_one_tile() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in SPACES {
        let mut rng = Seeded::splitmix64(72_350 + (n * 100 + na * 10 + nb) as u64);
        let at = Point::new(n, na, nb, Parity::None, &mut rng);
        let n_det = at.c.len();
        let what = format!("n {n}, ({na}, {nb})");
        let one = adjoint(&budget, &gpu, &at, at.scratch(n_det), 0.0);
        assert_eq!(one.tiles, Ok(1), "{what}");
        let narrow = 3 * n_det + rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, false) - 1;
        assert!(narrow >= at.scratch(1), "{what}");
        let tiled = adjoint(&budget, &gpu, &at, narrow, 0.0);
        assert_eq!(tiled.tiles, Ok(n_det), "{what}");
        for (got, one, name) in [(&tiled.c, &one.c, "c̄"), (&tiled.f, &one.f, "f̄")] {
            let err = relative(got, one);
            println!("{what}: {name} in tiles of one off one tile's by {err:e}");
            assert!(err < 1e-13, "{what}: {name} off one tile's by {err:e}");
        }
    }
}

/// Over CAS(6,6)'s one set, an even and an odd vector declared so: c̄ and f̄
/// within 1e-10 of the full walk's largest elements, in one tile of the
/// triangle and in tiles of seven, and added onto what the outputs hold: a
/// start of 1 comes back as the full walk's plus 1.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_folded_rdm4_f_adjoint_adds_the_full_walks_bars() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for parity in [Parity::Even, Parity::Odd] {
        let mut rng = Seeded::splitmix64(72_351);
        let mut at = Point::new(6, 3, 3, parity, &mut rng);
        let (n_det, walked) = (at.c.len(), triangle_len(at.alpha.count()));
        at.parity = Parity::None;
        let full = adjoint(&budget, &gpu, &at, at.scratch(n_det), 0.0);
        assert_eq!(full.tiles, Ok(1), "{parity:?}: the full walk");
        at.parity = parity;
        for width in [n_det, 7] {
            let what = format!("{parity:?}, width {width}");
            let mut got = adjoint(&budget, &gpu, &at, at.scratch(width), 1.0);
            assert_eq!(got.tiles, Ok(walked.div_ceil(width.min(walked))), "{what}");
            for (got, full, name) in [(&mut got.c, &full.c, "c̄"), (&mut got.f, &full.f, "f̄")] {
                got.iter_mut().for_each(|x| *x -= 1.0);
                let err = relative(got, full);
                println!("{what}: {name} off the full walk's by {err:e}");
                assert!(err < 1e-10, "{what}: {name} off the full walk's by {err:e}");
            }
        }
    }
}

/// The refusals, each before anything is enqueued, the outputs keeping what
/// they held: a scratch one double under `rdm4_f_adjoint_scratch_len(n,
/// n_det, 1)` is `Unsupported`, a vector one short `InvalidConfig`, a RAS
/// space `Unsupported`; and that least scratch runs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm4_f_adjoint_refuses_a_ras_space_a_short_scratch_and_a_wrong_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut rng = Seeded::splitmix64(72_352);
    let mut at = Point::new(4, 2, 1, Parity::None, &mut rng);
    let least = at.scratch(1);
    let check = |what: &str, at: &Point, scratch: usize, want: Option<ErrorKind>| {
        let bars = adjoint(&budget, &gpu, at, scratch, 2.0);
        assert_eq!(bars.tiles.err(), want, "{what}");
        let two = 2.0_f64.to_bits();
        let kept = bars.c.iter().chain(&bars.f).all(|x| x.to_bits() == two);
        assert_eq!(kept, want.is_some(), "{what}: the outputs");
    };
    check("the least scratch", &at, least, None);
    check("one short", &at, least - 1, Some(ErrorKind::Unsupported));
    at.c.pop();
    check("a wrong vector", &at, least, Some(ErrorKind::InvalidConfig));
    let ras = Ras::new(RAS_SPACES[0]);
    at.c = rng.uniform(ras.space.dimension());
    (at.alpha, at.beta) = (ras.alpha.clone(), ras.beta.clone());
    let wide = rdm4_f_adjoint_scratch_len(4, ras.extended.dimension(), 1);
    at.ras = Some(ras);
    check("a RAS space", &at, wide, Some(ErrorKind::Unsupported));
}
