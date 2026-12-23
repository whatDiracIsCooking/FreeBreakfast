//! `fb_ci::rdm::rdm4_f` on GPU 0 (tier 4): one vector's 4-RDM contracted
//! with a symmetric one-body f in its last generator, CASPT2's dm4f
//! (`docs/caspt2.md`, "Conventions and layouts"), against the host's
//! explicit operator product, at f = 1 against N dm3, in tiles of one
//! against one tile, and its refusals.
//!
//! The host builds F|c⟩ by `host_sigma` with no two-electron part, which is
//! `Σ f_tw E_tw c` applied link by link, and dm4f as `host_trans_rdm3`'s dm3
//! of c and F|c⟩, each `E` applied to a whole vector: the operators'
//! definitions, where the device gathers per determinant and sums by gemms.
//!
//! The bars, by analysis: against the host, 1e-12 of the largest element,
//! each element a sum of O(1) products over at most 400 determinants and
//! the n² terms of F, summed in another order by another route, so a few
//! ulps of the largest partial sum (the host oracles' bar in
//! `tests/rdm3_device.rs`). At f = 1 F|c⟩ is N|c⟩ to the roundoff of the
//! n diagonal terms each element sums, so dm4f is N dm3 at the same 1e-12.
//! Tiles of one against one tile, 1e-13 of the largest element: the same
//! products summed across tiles in another grouping, `rdm3`'s tiled bar.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod oracles;

use fb_ci::rdm::{Parity, rdm4_f, rdm4_f_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout as Scratch, Ledger,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part_mut};
use oracles::{host_sigma, host_trans_rdm3};

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// A random unit vector of `dim`.
fn unit(dim: usize, state: &mut u64) -> Vec<f64> {
    let mut x: Vec<f64> = (0..dim).map(|_| uniform(state)).collect();
    let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    x.iter_mut().for_each(|a| *a /= norm);
    x
}

/// A random unit vector over one set of `m` strings for both spins of
/// swap parity `sign`, `c(b, a) = sign c(a, b)`: `u + sign uᵀ` normalized.
fn of_parity(m: usize, sign: f64, state: &mut u64) -> Vec<f64> {
    let u = unit(m * m, state);
    let mut c: Vec<f64> = (0..m * m)
        .map(|k| u[k] + sign * u[(k % m) * m + k / m])
        .collect();
    let norm = c.iter().map(|a| a * a).sum::<f64>().sqrt();
    c.iter_mut().for_each(|a| *a /= norm);
    c
}

/// A random real symmetric `n × n` f, row-major.
fn random_f(n: usize, state: &mut u64) -> Vec<f64> {
    let mut f = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..=p {
            let x = uniform(state);
            f[p * n + q] = x;
            f[q * n + p] = x;
        }
    }
    f
}

/// `values` on GPU 0, synced.
fn device(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(0, values.len());
    let mut staged = budget.pinned::<f64>(0, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// The device copy of `set` in `table` on GPU 0, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// The ledger's budget on GPU 0, the library checked.
fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// A finished ledger on GPU 0 whose one step, `tables`, holds `device`'s
/// bytes of scratch: the lease the device tables are carved from.
fn tables(device: &Scratch) -> Ledger {
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, device.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    tables
}

/// [`rdm4_f`] of `c`, declared `parity`, over `alpha` and `beta` with `f`,
/// at a scratch of `scratch` doubles, dm4f filled with NaN's bytes first,
/// so a refusal shows it untouched: the tile count, or the refusal, and
/// dm4f as it is after it.
fn run(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    (c, parity): (&[f64], Parity),
    f: &[f64],
    scratch: usize,
) -> (Result<usize, ErrorKind>, Vec<f64>) {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let (cd, fd) = (device(budget, stream, c), device(budget, stream, f));
    let mut dm4f = budget.device::<f64>(0, alpha.n_orbitals().pow(6));
    stream.fill(&mut dm4f, 0xff).unwrap();
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let tiles = rdm4_f(
        gpu,
        (&dev_a, dev_b),
        (&cd, parity),
        &fd,
        &mut dm4f,
        &mut work,
    )
    .map_err(|e| e.kind);
    (tiles, read(budget, stream, &dm4f))
}

/// dm4f by the host's operators: `host_trans_rdm3`'s dm3 of `c` and F|c⟩.
fn host_rdm4_f(alpha: &StringSet, beta: &StringSet, c: &[f64], f: &[f64]) -> Vec<f64> {
    let n = alpha.n_orbitals();
    let fc = host_sigma(alpha, beta, 0.0, f, &vec![0.0; n.pow(4)], c);
    host_trans_rdm3(alpha, beta, c, &fc).1
}

/// `max |a − b|` over `max |b|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    let top = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    off / top.max(f64::MIN_POSITIVE)
}

/// A case: its orbitals and electrons of each spin, its vector's declared
/// parity, and the vector drawn from `state`: of that parity over one set,
/// or a random unit vector for [`Parity::None`].
fn case(
    (n, na, nb): (usize, usize, usize),
    parity: Parity,
    state: &mut u64,
) -> (StringSet, StringSet, Vec<f64>) {
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let c = match parity {
        Parity::Even => of_parity(alpha.count(), 1.0, state),
        Parity::Odd => of_parity(alpha.count(), -1.0, state),
        Parity::None => unit(alpha.count() * beta.count(), state),
    };
    (alpha, beta, c)
}

/// At seeded random vectors and a seeded random symmetric f, CAS(4,4) and
/// CAS(6,6) singlets declared even (the triangle's walk) and one declared
/// none, an odd CAS(4,4) vector, and the doublets CAS(3,4) and CAS(5,6):
/// dm4f in one tile within 1e-12 of the host operator product's largest
/// element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm4_f_matches_the_host_operator_product() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (shape, parity) in [
        ((4, 2, 2), Parity::Even),
        ((6, 3, 3), Parity::Even),
        ((4, 2, 2), Parity::None),
        ((4, 2, 2), Parity::Odd),
        ((4, 2, 1), Parity::None),
        ((6, 3, 2), Parity::None),
    ] {
        let mut state = 4700 + (shape.0 * 100 + shape.1 * 10 + shape.2) as u64;
        let (alpha, beta, c) = case(shape, parity, &mut state);
        let n = shape.0;
        let f = random_f(n, &mut state);
        let n_det = c.len();
        let scratch = rdm4_f_scratch_len(n, n_det, n_det, parity);
        let (tiles, got) = run(&budget, &gpu, (&alpha, &beta), (&c, parity), &f, scratch);
        let what = format!("{shape:?} {parity:?}");
        assert_eq!(tiles, Ok(1), "{what}");
        let err = relative(&got, &host_rdm4_f(&alpha, &beta, &c, &f));
        assert!(err < 1e-12, "{what}: dm4f off the host's by {err:e}");
    }
}

/// At f = 1, F|c⟩ = N|c⟩: dm4f within 1e-12 of N times the host's dm3,
/// over a CAS(6,6) singlet declared even and a CAS(5,6) doublet.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_f_one_rdm4_f_is_n_dm3() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (shape, parity) in [((6, 3, 3), Parity::Even), ((6, 3, 2), Parity::None)] {
        let mut state = 4701 + (shape.1 * 10 + shape.2) as u64;
        let (alpha, beta, c) = case(shape, parity, &mut state);
        let n = shape.0;
        let one: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let scratch = rdm4_f_scratch_len(n, c.len(), c.len(), parity);
        let (tiles, got) = run(&budget, &gpu, (&alpha, &beta), (&c, parity), &one, scratch);
        let what = format!("{shape:?} {parity:?}");
        assert_eq!(tiles, Ok(1), "{what}");
        let electrons = (shape.1 + shape.2) as f64;
        let (_, dm3) = host_trans_rdm3(&alpha, &beta, &c, &c);
        let want: Vec<f64> = dm3.iter().map(|x| electrons * x).collect();
        let err = relative(&got, &want);
        assert!(err < 1e-12, "{what}: dm4f off N dm3 by {err:e}");
    }
}

/// In tiles of one determinant, the smallest the scratch admits, dm4f
/// within 1e-13 of one tile's largest element, over a CAS(4,4) vector
/// declared none, its 36 determinants walked, and a CAS(6,6) singlet
/// declared even, the 210 of its triangle.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn tiles_of_one_match_one_tile() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (shape, parity, walked) in [
        ((4, 2, 2), Parity::None, 36),
        ((6, 3, 3), Parity::Even, 210),
    ] {
        let mut state = 4702 + (shape.0 * 100) as u64;
        let (alpha, beta, c) = case(shape, parity, &mut state);
        let n = shape.0;
        let f = random_f(n, &mut state);
        let sets = (&alpha, &beta);
        let whole = rdm4_f_scratch_len(n, c.len(), walked, parity);
        let (tiles, want) = run(&budget, &gpu, sets, (&c, parity), &f, whole);
        let what = format!("{shape:?} {parity:?}");
        assert_eq!(tiles, Ok(1), "{what}: one tile");
        let least = rdm4_f_scratch_len(n, c.len(), 1, parity);
        let (tiles, got) = run(&budget, &gpu, sets, (&c, parity), &f, least);
        assert_eq!(tiles, Ok(walked), "{what}: tiles of one");
        let err = relative(&got, &want);
        assert!(err < 1e-13, "{what}: tiles of one off one tile by {err:e}");
    }
}

/// The refusals, each before anything is enqueued, dm4f keeping its NaNs:
/// a scratch of `rdm4_f_scratch_len(n, n_det, 1, Parity::None) − 1`
/// doubles and of none is `Unsupported`, as are seventeen orbitals, past
/// the one-hop kernels' 16; a vector one short or one long is
/// `InvalidConfig`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm4_f_refuses_a_budget_under_one_determinant_and_a_wrong_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (alpha, beta) = (StringSet::new(4, 2).unwrap(), StringSet::new(4, 1).unwrap());
    let n_det = alpha.count() * beta.count();
    let mut state = 4703;
    let c = unit(n_det + 1, &mut state);
    let f = random_f(4, &mut state);
    let whole = rdm4_f_scratch_len(4, n_det, n_det, Parity::None);
    let least = rdm4_f_scratch_len(4, n_det, 1, Parity::None);
    for (v, scratch, kind) in [
        (&c[..n_det], least - 1, ErrorKind::Unsupported),
        (&c[..n_det], 0, ErrorKind::Unsupported),
        (&c[..n_det - 1], whole, ErrorKind::InvalidConfig),
        (&c[..], whole, ErrorKind::InvalidConfig),
    ] {
        let none = (v, Parity::None);
        let (tiles, got) = run(&budget, &gpu, (&alpha, &beta), none, &f, scratch);
        let what = format!("{} doubles, scratch {scratch}", v.len());
        assert_eq!(tiles, Err(kind), "{what}");
        assert!(got.iter().all(|x| x.is_nan()), "{what}: dm4f was written");
    }
    let wide = StringSet::new(17, 1).unwrap();
    let c = unit(wide.count().pow(2), &mut state);
    let f = random_f(17, &mut state);
    let (tiles, got) = run(&budget, &gpu, (&wide, &wide), (&c, Parity::None), &f, 1);
    assert_eq!(tiles, Err(ErrorKind::Unsupported), "seventeen orbitals");
    assert!(
        got.iter().all(|x| x.is_nan()),
        "seventeen orbitals: dm4f was written"
    );
}
