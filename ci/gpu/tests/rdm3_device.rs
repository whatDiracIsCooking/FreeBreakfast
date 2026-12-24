//! `fb_ci::rdm::rdm3` on GPU 0 (tier 4): one vector's dm3, f3ca and f3ac
//! against PySCF's `make_dm123` and `_contract4pdm` on the NEVPT2 goldens
//! that carry them, tiled against one tile, against the host oracle
//! `host_rdm3` over open shells, and its refusals. And
//! `fb_ci::rdm::trans_rdm3`: the transition dm1, dm2 and dm3 of every
//! ordered pair of roots against the QD-NEVPT2 goldens, at bra = ket
//! against `rdm3`'s dm3, against the host oracles `host_trans_rdm1` and
//! `host_trans_rdm3` over open shells, and its refusals. And
//! `fb_ci::rdm::trans_rdm3_f3`: the same pairs' dm1, dm2, dm3, f3ca and
//! f3ac against the QD-NEVPT2 goldens, and at bra = ket against `rdm3`'s.
//! And `fb_ci::rdm::rdm3_adjoint`: against `rdm3` itself, which is quadratic in
//! the vector and linear in `(tu|vw)`, by differences along each, tiled
//! against one tile, and its refusals (each test's doc gives its bar). And
//! `fb_ci::rdm::trans_rdm3_adjoint`: against `trans_rdm3` by duality, dm3
//! being linear in the bra and in the ket, in one tile and in tiles of
//! one, at bra = ket against `rdm3_adjoint`, and its refusals. And
//! `fb_ci::rdm::trans_rdm3_f3_adjoint`: against `trans_rdm3_f3` by
//! duality, bilinear in the vectors and linear in `(tu|vw)`, and its
//! refusals. And `trans_rdm3` over a RAS space (`docs/rasscf.md`, "The
//! space"), the RASPT2 goldens' four typed in from their specs with seeded
//! vectors: against the CAS sector's operator products on the embedded
//! vectors (`oracles::space::embed`), at limits that do not bind against
//! the CAS path, the planted reach-0 dm2's miss, and the other builds'
//! refusal of a space.
//!
//! The goldens are `fb-mcscf`'s, `mcscf/gpu/tests/data/nevpt2/` (that
//! directory's README has their layout), read here by path from this
//! crate's manifest, as `fb-steps` reads the tree's `tests/data`: N₂'s
//! CAS(4,4) over DF-RHF and over DF-CASSCF orbitals and its CAS(8,8), and
//! stretched water's CAS(2,2), the four cases up to CAS(8,8) that carry
//! dm3 and the f3s. Their `.npy`
//! files are read by [`npy`], a reader of exactly what that generator
//! writes, since `fb-ci` reaches no `fb-io` by any edge.
//!
//! The bars, by analysis: against PySCF, 1e-10 on each element, the vector
//! and the integrals being the stored ones, each element a sum of O(1)
//! products over the determinants (and for the f3s over three orbital
//! indices), so the difference is the two summations' roundoff, ~1e-15 a
//! term. Tiled against one tile, 1e-13 of each tensor's largest element:
//! the same products, summed across tiles in another grouping, so a few
//! ulps of the partial sums, which are of the largest element's size (f3
//! reaches 35 at CAS(8,8), whose ulp is 7e-15; an absolute 1e-13 there
//! would be 14 ulps, and the measured 7e-14 is 10). Against the oracle, 1e-12 of
//! the largest element: the same sums in another order and by another
//! route (the 4-RDM contracted directly, where the device takes fdm2 and
//! the wedge).
//!
//! The transition's goldens are `fb-mcscf`'s too,
//! `mcscf/gpu/tests/data/qd_nevpt2/` (that directory's README, "`qd_nevpt2/`",
//! has their layout): each case's signed CI vectors, whose signs fix every
//! pair's phase, and each ordered pair's dm1, dm2 and dm3. Their bar is the
//! one-vector build's against PySCF, 1e-10 on each element, for the same
//! reason: the vectors are the stored ones, each element a sum of O(1)
//! products over at most 4 900 determinants, so the two summations differ
//! by ~1e-15 a term, at one tile and at seven determinants a tile alike.
//! The same directories carry each pair's f3ca and f3ac, the explicit
//! transition 4-RDM contracted by the generator's einsum, which
//! `trans_rdm3_f3`'s tests read (their docs give the bars).
//! At bra = ket and one tile, dm3 is `rdm3`'s by the same gather and gemm
//! in the same order, held at 1e-13 of the largest element (`rdm3`'s
//! tiled bar), which an operation-for-operation build meets at zero.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod oracles;

use fb_ci::rdm::{
    Parity, rdm3, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_scratch_len, trans_rdm3,
    trans_rdm3_adjoint, trans_rdm3_f3, trans_rdm3_f3_adjoint,
};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::binomial;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout as Scratch, Ledger,
};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part, part_mut};
use oracles::{host_rdm3, host_trans_rdm1, host_trans_rdm3};
use std::path::{Path, PathBuf};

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

/// Random real `(tu|vw)` over `n` orbitals, `n⁴` row-major, with the
/// eightfold symmetry real orbitals give.
fn random_eri(n: usize, state: &mut u64) -> Vec<f64> {
    let mut eri = vec![0.0; n.pow(4)];
    let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
    for t in 0..n {
        for u in 0..=t {
            for v in 0..n {
                for w in 0..=v {
                    if t * n + u < v * n + w {
                        continue;
                    }
                    let x = uniform(state);
                    for (a, b) in [((t, u), (v, w)), ((v, w), (t, u))] {
                        for (p, q) in [a, (a.1, a.0)] {
                            for (r, s) in [b, (b.1, b.0)] {
                                eri[at(p, q, r, s)] = x;
                            }
                        }
                    }
                }
            }
        }
    }
    eri
}

/// The `.npy` files the NEVPT2 generator writes: `'<f8'`, C or Fortran
/// order, format 1 to 3. Returns the shape and the elements in C order.
fn npy(path: &Path) -> (Vec<usize>, Vec<f64>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "{}", path.display());
    let (len, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        (len as usize, 12)
    };
    let header = std::str::from_utf8(&bytes[start..start + len]).unwrap();
    assert!(
        header.contains("'descr': '<f8'"),
        "{}: {header}",
        path.display()
    );
    let fortran = header.contains("'fortran_order': True");
    let shape_at = header.find("'shape': (").unwrap() + "'shape': (".len();
    let shape: Vec<usize> = header[shape_at..header[shape_at..].find(')').unwrap() + shape_at]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let data: Vec<f64> = bytes[start + len..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    assert_eq!(
        data.len(),
        shape.iter().product::<usize>(),
        "{}",
        path.display()
    );
    if !fortran || shape.len() < 2 {
        return (shape, data);
    }
    // Fortran order: the first index fastest. Walk C order's indices and
    // read each element at its Fortran offset.
    let mut c = vec![0.0; data.len()];
    let mut index = vec![0; shape.len()];
    for x in &mut c {
        let mut at = 0;
        for d in (0..shape.len()).rev() {
            at = at * shape[d] + index[d];
        }
        *x = data[at];
        for d in (0..shape.len()).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    (shape, c)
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

/// The device copy of `set` in `table` on GPU 0, with the tables of
/// `spaces`, a restricted space and its extended one, when it is their α
/// set, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
    spaces: Option<(&Space, &Space)>,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    let pending = match spaces {
        Some(spaces) => copy.upload_space(stream, set, spaces, staging),
        None => copy.upload(stream, set, staging),
    };
    drop(pending.unwrap().sync().unwrap());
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

/// One call's result: the tile count, or the refusal, and dm3, f3ca and
/// f3ac as they are after it.
type Run = (Result<usize, ErrorKind>, [Vec<f64>; 3]);

/// [`rdm3`] of `c` over `alpha` and `beta` with `eri`, declared with no
/// parity: [`run_as`]'s full walk.
fn run(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: (&StringSet, &StringSet),
    c: &[f64],
    eri: &[f64],
    scratch: usize,
) -> Run {
    run_as(budget, gpu, sets, (c, Parity::None), eri, scratch)
}

/// [`rdm3`] of `c`, declared `parity`, over `alpha` and `beta` with `eri`,
/// at a scratch of `scratch` doubles, the outputs filled with NaN's bytes
/// first, so a refusal shows them untouched.
fn run_as(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    (c, parity): (&[f64], Parity),
    eri: &[f64],
    scratch: usize,
) -> Run {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, None);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let n6 = alpha.n_orbitals().pow(6);
    let (cd, eri_d) = (device(budget, stream, c), device(budget, stream, eri));
    let mut out = [0; 3].map(|_| budget.device::<f64>(0, n6));
    for o in &mut out {
        stream.fill(o, 0xff).unwrap();
    }
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let [dm3, f3ca, f3ac] = &mut out;
    let tiles = rdm3(
        gpu,
        (&dev_a, dev_b),
        (&cd, parity),
        &eri_d,
        dm3,
        f3ca,
        f3ac,
        &mut work,
    )
    .map_err(|e| e.kind);
    (tiles, out.map(|o| read(budget, stream, &o)))
}

/// `max |a − b|`.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `max |a − b|` over `max |b|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    let top = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    off(a, b) / top.max(f64::MIN_POSITIVE)
}

/// The NEVPT2 goldens' directory, `fb-mcscf`'s.
fn goldens() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mcscf/gpu/tests/data/nevpt2")
}

/// A golden case: its sets, its CI vector, its `(tu|vw)` (from the
/// physicists' `h2e[p, q, r, s] = (pr|qs)`), and PySCF's dm3, f3ca and
/// f3ac.
struct Case {
    name: String,
    alpha: StringSet,
    beta: StringSet,
    ci: Vec<f64>,
    eri: Vec<f64>,
    want: [Vec<f64>; 3],
}

/// The cases of `nevpt2_cases.json` that carry dm3 and the f3s.
fn cases() -> Vec<Case> {
    let dir = goldens();
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("nevpt2_cases.json")).unwrap())
            .unwrap();
    let mut out = Vec::new();
    for (name, case) in doc["cases"].as_object().unwrap() {
        if !case["rdm3"].as_bool().unwrap() {
            continue;
        }
        let n = case["ncas"].as_u64().unwrap() as usize;
        let ne = case["nelecas"].as_array().unwrap();
        let (na, nb) = (
            ne[0].as_u64().unwrap() as usize,
            ne[1].as_u64().unwrap() as usize,
        );
        let at = dir.join(name);
        let (shape, ci) = npy(&at.join("ci.npy"));
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        assert_eq!(shape, [alpha.count(), beta.count()], "{name}");
        let (_, h2e) = npy(&at.join("h2e.npy"));
        let mut eri = vec![0.0; n.pow(4)];
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        eri[((t * n + u) * n + v) * n + w] = h2e[((t * n + v) * n + u) * n + w];
                    }
                }
            }
        }
        let want = ["dm3", "f3ca", "f3ac"].map(|a| npy(&at.join(format!("{a}.npy"))).1);
        out.push(Case {
            name: name.clone(),
            alpha,
            beta,
            ci,
            eri,
            want,
        });
    }
    out
}

/// Against PySCF: on each golden case that carries them, dm3, f3ca and
/// f3ac in one tile within 1e-10 of `make_dm123`'s and `_contract4pdm`'s
/// on each element; and on the two CAS(4,4) cases, within 1e-12 of the
/// largest element of the host oracle's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm3_matches_pyscfs_make_dm123_and_contract4pdm() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let cases = cases();
    assert_eq!(cases.len(), 4, "the four cases up to CAS(8,8)");
    for case in &cases {
        let n = case.alpha.n_orbitals();
        let n_det = case.ci.len();
        let sets = (&case.alpha, &case.beta);
        let (tiles, got) = run(
            &budget,
            &gpu,
            sets,
            &case.ci,
            &case.eri,
            rdm3_scratch_len(n, n_det, n_det, Parity::None),
        );
        assert_eq!(tiles, Ok(1), "{}: one tile", case.name);
        for ((g, w), what) in got.iter().zip(&case.want).zip(["dm3", "f3ca", "f3ac"]) {
            let err = off(g, w);
            assert!(err < 1e-10, "{}: {what} off PySCF's by {err:e}", case.name);
        }
        if n == 4 {
            let (dm3, f3ca, f3ac) = host_rdm3(&case.alpha, &case.beta, &case.ci, &case.eri);
            for ((g, w), what) in got
                .iter()
                .zip([dm3, f3ca, f3ac])
                .zip(["dm3", "f3ca", "f3ac"])
            {
                let err = relative(g, &w);
                assert!(
                    err < 1e-12,
                    "{}: {what} off the oracle's by {err:e}",
                    case.name
                );
            }
        }
    }
}

/// Tiled against one tile: on each golden case, scratches of
/// `rdm3_scratch_len(n, n_det, w + 1, Parity::None) − 1` doubles give tiles
/// of exactly w, the count saying so: w = 1 and 7 on the CAS(4,4) cases (36
/// determinants: 36 tiles, and 6 with the last one) and 23 on CAS(8,8)
/// (4900: 214 tiles, the last one determinant). Each tensor within 1e-13
/// of the largest element of the one tile's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn tiles_at_a_small_budget_match_one_tile() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in &cases() {
        let n = case.alpha.n_orbitals();
        let n_det = case.ci.len();
        let sets = (&case.alpha, &case.beta);
        let (_, whole) = run(
            &budget,
            &gpu,
            sets,
            &case.ci,
            &case.eri,
            rdm3_scratch_len(n, n_det, n_det, Parity::None),
        );
        let widths: &[usize] = if n == 4 { &[1, 7] } else { &[23] };
        for &w in widths {
            let scratch = rdm3_scratch_len(n, n_det, w + 1, Parity::None) - 1;
            let (tiles, got) = run(&budget, &gpu, sets, &case.ci, &case.eri, scratch);
            assert_eq!(tiles, Ok(n_det.div_ceil(w)), "{}: width {w}", case.name);
            for ((g, x), what) in got.iter().zip(&whole).zip(["dm3", "f3ca", "f3ac"]) {
                let err = relative(g, x);
                assert!(
                    err < 1e-13,
                    "{}, width {w}: {what} off one tile's by {err:e}",
                    case.name
                );
            }
        }
    }
}

/// Any N_α and N_β: on random unit vectors and random symmetric `(tu|vw)`,
/// dm3, f3ca and f3ac within 1e-12 of the largest element of the host
/// oracle's, in one tile and at width 7, over N_α > N_β, N_α < N_β, an
/// empty spin, a full one and one orbital.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn open_shells_match_the_host_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in [
        (4, 2, 1),
        (4, 1, 3),
        (5, 3, 2),
        (6, 3, 2),
        (4, 2, 0),
        (4, 4, 2),
        (1, 1, 0),
    ] {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let n_det = alpha.count() * beta.count();
        let mut state = 3273 + (n * 100 + na * 10 + nb) as u64;
        let c = unit(n_det, &mut state);
        let eri = random_eri(n, &mut state);
        let (dm3, f3ca, f3ac) = host_rdm3(&alpha, &beta, &c, &eri);
        for width in [n_det, 7] {
            let scratch = rdm3_scratch_len(n, n_det, width, Parity::None);
            let (tiles, got) = run(&budget, &gpu, (&alpha, &beta), &c, &eri, scratch);
            let what = format!("n {n}, ({na}, {nb}), width {width}");
            assert_eq!(tiles, Ok(n_det.div_ceil(width.min(n_det))), "{what}");
            for ((g, w), name) in got
                .iter()
                .zip([&dm3, &f3ca, &f3ac])
                .zip(["dm3", "f3ca", "f3ac"])
            {
                let err = relative(g, w);
                assert!(err < 1e-12, "{what}: {name} off the oracle's by {err:e}");
            }
        }
    }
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

/// Over the spin-swap triangle: at CAS(6,6), 20 strings a spin, 400
/// determinants and a triangle of 210, on random unit vectors of each
/// parity and random symmetric `(tu|vw)`, [`rdm3`] and [`trans_rdm3`]
/// declared even or odd, in the scratch `rdm3_scratch_len` gives a folded
/// call, Φ and Φ̃ over the triangle's rows alone, against the same
/// calls declared with no parity, today's full walk, in one tile and at
/// width 7: an even and an odd
/// vector's dm3, f3ca and f3ac, and the transitions between two even and
/// two odd vectors, within 1e-10 of each tensor's largest element (the
/// milestone's bar; the fold sums the same products in another order and
/// grouping, a few ulps, as the prototype measured 7.3e-15 at CAS(12,12)),
/// the tile counts the triangle's. A vector of neither parity, declared
/// none, walks every determinant, as do two sets of different electron
/// counts declared even and an even bra with an odd ket, whose transition
/// RDMs are zero to 1e-10 against the unit vectors' O(1) RDMs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folded_builds_match_the_full_walk() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let set = StringSet::new(6, 3).unwrap();
    let sets = (&set, &set);
    let (n, m) = (6, set.count());
    let (n_det, n_tri) = (m * m, m * (m + 1) / 2);
    let mut state = 4234;
    let even = of_parity(m, 1.0, &mut state);
    let odd = of_parity(m, -1.0, &mut state);
    let even2 = of_parity(m, 1.0, &mut state);
    let odd2 = of_parity(m, -1.0, &mut state);
    let neither = unit(n_det, &mut state);
    let eri = random_eri(n, &mut state);
    let check = |what: &str, got: &[Vec<f64>; 3], want: &[Vec<f64>; 3], names: [&str; 3]| {
        for ((g, w), name) in got.iter().zip(want).zip(names) {
            let err = relative(g, w);
            assert!(err < 1e-10, "{what}: {name} off the full walk's by {err:e}");
        }
    };
    for width in [n_det, 7] {
        let scratch = rdm3_scratch_len(n, n_det, width, Parity::None);
        let tiles = |walked: usize| Ok(walked.div_ceil(width.min(walked)));
        for (name, c, parity) in [("even", &even, Parity::Even), ("odd", &odd, Parity::Odd)] {
            let what = format!("rdm3 {name}, width {width}");
            let (_, want) = run(&budget, &gpu, sets, c, &eri, scratch);
            // Φ and Φ̃ over the triangle's rows alone.
            let folded = rdm3_scratch_len(n, n_det, width, parity);
            let (got_tiles, got) = run_as(&budget, &gpu, sets, (c, parity), &eri, folded);
            assert_eq!(got_tiles, tiles(n_tri), "{what}");
            check(&what, &got, &want, ["dm3", "f3ca", "f3ac"]);
        }
        let (got_tiles, _) = run_as(&budget, &gpu, sets, (&neither, Parity::None), &eri, scratch);
        assert_eq!(
            got_tiles,
            tiles(n_det),
            "rdm3 of neither parity, width {width}"
        );
        let scratch = trans_scratch(n, n_det, width);
        for (name, (bra, ket), parity) in [
            ("even", (&even, &even2), Parity::Even),
            ("odd", (&odd, &odd2), Parity::Odd),
        ] {
            let what = format!("trans_rdm3 {name}, width {width}");
            let (_, want) = run_trans(&budget, &gpu, sets, (bra, ket), scratch);
            let folded = trans_scratch(n, n_tri, width);
            let (got_tiles, got) = run_trans_as(
                &budget,
                &gpu,
                (sets, None),
                (bra, ket),
                (parity, parity),
                folded,
            );
            assert_eq!(got_tiles, tiles(n_tri), "{what}");
            check(&what, &got, &want, ["dm1", "dm2", "dm3"]);
        }
        let what = format!("trans_rdm3 even, odd, width {width}");
        let opposite = (Parity::Even, Parity::Odd);
        let (got_tiles, got) = run_trans_as(
            &budget,
            &gpu,
            (sets, None),
            (&even, &odd),
            opposite,
            scratch,
        );
        assert_eq!(got_tiles, tiles(n_det), "{what}");
        for (g, name) in got.iter().zip(["dm1", "dm2", "dm3"]) {
            let top = g.iter().fold(0.0_f64, |t, x| t.max(x.abs()));
            assert!(top < 1e-10, "{what}: {name} reaches {top:e}, not zero");
        }
    }
    // Two sets of different electron counts, declared even, walk every
    // determinant: there is no swap between them.
    let (alpha, beta) = (StringSet::new(6, 3).unwrap(), StringSet::new(6, 2).unwrap());
    let n_det = alpha.count() * beta.count();
    let c = unit(n_det, &mut state);
    let scratch = rdm3_scratch_len(n, n_det, 7, Parity::None);
    let (got_tiles, _) = run_as(
        &budget,
        &gpu,
        (&alpha, &beta),
        (&c, Parity::Even),
        &eri,
        scratch,
    );
    assert_eq!(
        got_tiles,
        Ok(n_det.div_ceil(7)),
        "rdm3 over (3, 2) declared even"
    );
}

/// The refusals, each before anything is enqueued, the outputs keeping
/// their NaNs: a scratch of `rdm3_scratch_len(n, n_det, 1, Parity::None) − 1`
/// doubles and of none is `Unsupported`, as are seventeen orbitals, past the
/// one-hop kernels' 16; a vector one short or one long is `InvalidConfig`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_budget_under_one_determinant_and_a_wrong_vector_are_refused() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (n, na, nb) = (4, 2, 1);
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let n_det = alpha.count() * beta.count();
    let mut state = 77;
    let c = unit(n_det + 1, &mut state);
    let eri = random_eri(n, &mut state);
    let whole = rdm3_scratch_len(n, n_det, n_det, Parity::None);
    let refusals = [
        (
            &c[..n_det],
            rdm3_scratch_len(n, n_det, 1, Parity::None) - 1,
            ErrorKind::Unsupported,
        ),
        (&c[..n_det], 0, ErrorKind::Unsupported),
        (&c[..n_det - 1], whole, ErrorKind::InvalidConfig),
        (&c[..], whole, ErrorKind::InvalidConfig),
    ];
    for (v, scratch, kind) in refusals {
        let (tiles, got) = run(&budget, &gpu, (&alpha, &beta), v, &eri, scratch);
        let what = format!("{} doubles, scratch {scratch}", v.len());
        assert_eq!(tiles, Err(kind), "{what}");
        assert!(
            got.iter().flatten().all(|x| x.is_nan()),
            "{what}: an output was written"
        );
    }
    // The least scratch that holds one determinant runs, one tile each.
    let (tiles, _) = run(
        &budget,
        &gpu,
        (&alpha, &beta),
        &c[..n_det],
        &eri,
        rdm3_scratch_len(n, n_det, 1, Parity::None),
    );
    assert_eq!(tiles, Ok(n_det));
    // Past the one-hop kernels' 16 orbitals, whatever the scratch.
    let wide = StringSet::new(17, 1).unwrap();
    let c = unit(wide.count().pow(2), &mut state);
    let eri = random_eri(17, &mut state);
    let (tiles, got) = run(&budget, &gpu, (&wide, &wide), &c, &eri, 1);
    assert_eq!(tiles, Err(ErrorKind::Unsupported), "seventeen orbitals");
    assert!(
        got.iter().flatten().all(|x| x.is_nan()),
        "seventeen orbitals: an output was written"
    );
}

/// [`trans_rdm3`] of `bra` and `ket` over `alpha` and `beta`, declared with
/// no parity: [`run_trans_as`]'s full walk.
fn run_trans(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    sets: (&StringSet, &StringSet),
    vectors: (&[f64], &[f64]),
    scratch: usize,
) -> Run {
    let none = (Parity::None, Parity::None);
    run_trans_as(budget, gpu, (sets, None), vectors, none, scratch)
}

/// [`trans_rdm3`] of `bra` and `ket`, declared `parity`, over `alpha` and
/// `beta`, and over `spaces`, a restricted space and its extended one, when
/// given, at a scratch of `scratch` doubles, the outputs filled with NaN's
/// bytes first, so a refusal shows them untouched: the tile count, or the
/// refusal, and dm1, dm2 and dm3 as they are after it.
fn run_trans_as(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    ((alpha, beta), spaces): ((&StringSet, &StringSet), Option<(&Space, &Space)>),
    (bra, ket): (&[f64], &[f64]),
    parity: (Parity, Parity),
    scratch: usize,
) -> Run {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, spaces);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let n = alpha.n_orbitals();
    let (bra_d, ket_d) = (device(budget, stream, bra), device(budget, stream, ket));
    let mut out = [n.pow(2), n.pow(4), n.pow(6)].map(|len| budget.device::<f64>(0, len));
    for o in &mut out {
        stream.fill(o, 0xff).unwrap();
    }
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let [dm1, dm2, dm3] = &mut out;
    let tiles = trans_rdm3(
        gpu,
        (&dev_a, dev_b),
        (&bra_d, &ket_d),
        parity,
        (dm1, dm2, dm3),
        &mut work,
    )
    .map_err(|e| e.kind);
    (tiles, out.map(|o| read(budget, stream, &o)))
}

/// The scratch [`trans_rdm3`] takes over `n` orbitals and `n_det` rows of
/// Φ, every determinant or the triangle's folded, for a tile of `width`:
/// the bra's Φ (`n² n_det`), the two
/// pair indices (`2 n² C(n, ⌊n/2⌋)`) and Out (`n² P`, P the pair wedge's
/// `n² (n² + 1) / 2` rows), then R and L2, `n² + P` doubles a determinant.
fn trans_scratch(n: usize, n_det: usize, width: usize) -> usize {
    let strings = binomial(n as i32, (n / 2) as i32) as usize;
    let rows = n * n * (n * n + 1) / 2;
    n * n * n_det + 2 * n * n * strings + n * n * rows + width * (n * n + rows)
}

/// Against the QD-NEVPT2 goldens: on each case of `qd_nevpt2.json`, every
/// ordered pair (I, J) of its signed roots, the diagonal's among them,
/// dm1, dm2 and dm3 within 1e-10 of `pair_I_J`'s on each element, in one
/// tile and at seven determinants a tile.
/// Slow (`docs/testing.md`, "Slow cases"): every pair of the seven QD goldens, read from their file; `trans_rdm3_over_open_shells_matches_the_host_oracles` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_matches_every_pair_of_the_qd_goldens() {
    if fast_tests() {
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mcscf/gpu/tests/data/qd_nevpt2");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("qd_nevpt2.json")).unwrap())
            .unwrap();
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7, "the seven QD cases");
    let mut pairs = 0;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["ncas"].as_u64().unwrap() as usize;
        // A singlet's electrons, split evenly, or a pair (N_α, N_β).
        let (na, nb) = match &case["nelecas"] {
            serde_json::Value::Array(ne) => (
                ne[0].as_u64().unwrap() as usize,
                ne[1].as_u64().unwrap() as usize,
            ),
            ne => {
                let ne = ne.as_u64().unwrap() as usize;
                (ne - ne / 2, ne / 2)
            }
        };
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let n_det = alpha.count() * beta.count();
        let nroots = case["nroots"].as_u64().unwrap() as usize;
        let at = dir.join(name);
        let (shape, ci) = npy(&at.join("ci.npy"));
        assert_eq!(shape, [nroots, alpha.count(), beta.count()], "{name}");
        let root = |r: usize| &ci[r * n_det..(r + 1) * n_det];
        for i in 0..nroots {
            for j in 0..nroots {
                let pair = at.join(format!("pair_{i}_{j}"));
                let want = ["dm1", "dm2", "dm3"].map(|a| npy(&pair.join(format!("{a}.npy"))).1);
                for width in [n_det, 7] {
                    let (tiles, got) = run_trans(
                        &budget,
                        &gpu,
                        (&alpha, &beta),
                        (root(i), root(j)),
                        trans_scratch(n, n_det, width),
                    );
                    let what = format!("{name}, pair ({i}, {j}), width {width}");
                    assert_eq!(tiles, Ok(n_det.div_ceil(width)), "{what}");
                    for ((g, w), array) in got.iter().zip(&want).zip(["dm1", "dm2", "dm3"]) {
                        let err = off(g, w);
                        assert!(err < 1e-10, "{what}: {array} off the golden's by {err:e}");
                    }
                }
                pairs += 1;
            }
        }
    }
    // Three SA-2 cases of four pairs and four SA-3 cases of nine.
    assert_eq!(pairs, 3 * 4 + 4 * 9, "every ordered pair");
}

/// [`trans_rdm3_f3`] of `bra` and `ket` over `alpha` and `beta` with
/// `eri`, declared with no parity, at a scratch of `scratch` doubles, the
/// outputs filled with NaN's bytes first: the tile count, or the refusal,
/// and dm1, dm2, dm3, f3ca and f3ac as they are after it.
fn run_trans_f3(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    (bra, ket): (&[f64], &[f64]),
    eri: &[f64],
    scratch: usize,
) -> (Result<usize, ErrorKind>, [Vec<f64>; 5]) {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, None);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let n = alpha.n_orbitals();
    let (bra_d, ket_d) = (device(budget, stream, bra), device(budget, stream, ket));
    let eri_d = device(budget, stream, eri);
    let mut out =
        [n.pow(2), n.pow(4), n.pow(6), n.pow(6), n.pow(6)].map(|len| budget.device::<f64>(0, len));
    for o in &mut out {
        stream.fill(o, 0xff).unwrap();
    }
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let [dm1, dm2, dm3, f3ca, f3ac] = &mut out;
    let tiles = trans_rdm3_f3(
        gpu,
        (&dev_a, dev_b),
        (&bra_d, &ket_d),
        (Parity::None, Parity::None),
        &eri_d,
        (dm1, dm2, dm3),
        (f3ca, f3ac),
        &mut work,
    )
    .map_err(|e| e.kind);
    (tiles, out.map(|o| read(budget, stream, &o)))
}

/// Against the QD-NEVPT2 goldens: on each case of `qd_nevpt2.json`, every
/// ordered pair (I, J) of its signed roots, the diagonal's among them,
/// `trans_rdm3_f3`'s dm1, dm2 and dm3 within 1e-10 of `pair_I_J`'s on each
/// element, as `trans_rdm3`'s are, and f3ca and f3ac within 1e-12 of the
/// largest element of `pair_I_J`'s, the generator's `F3_TOL`, in one tile
/// and at seven determinants a tile. The golden f3s are the explicit
/// transition 4-RDM contracted by one einsum; the device's are the same
/// products summed over the determinants and three orbital indices in
/// another order, at most CAS(4,6)'s 36 determinants and 4³ index terms,
/// so ~1e-15 a term of an element of the largest's size.
/// Slow (`docs/testing.md`, "Slow cases"): every pair of the seven QD goldens, read from their file; `trans_rdm3_f3_at_bra_equal_ket_is_rdm3s` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_f3_matches_every_pair_of_the_qd_goldens() {
    if fast_tests() {
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mcscf/gpu/tests/data/qd_nevpt2");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("qd_nevpt2.json")).unwrap())
            .unwrap();
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7, "the seven QD cases");
    let mut pairs = 0;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["ncas"].as_u64().unwrap() as usize;
        let (na, nb) = match &case["nelecas"] {
            serde_json::Value::Array(ne) => (
                ne[0].as_u64().unwrap() as usize,
                ne[1].as_u64().unwrap() as usize,
            ),
            ne => {
                let ne = ne.as_u64().unwrap() as usize;
                (ne - ne / 2, ne / 2)
            }
        };
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let n_det = alpha.count() * beta.count();
        let nroots = case["nroots"].as_u64().unwrap() as usize;
        let at = dir.join(name);
        let (shape, ci) = npy(&at.join("ci.npy"));
        assert_eq!(shape, [nroots, alpha.count(), beta.count()], "{name}");
        // (tu|vw) from the physicists' h2e[p, q, r, s] = (pr|qs).
        let (_, h2e) = npy(&at.join("h2e.npy"));
        let mut eri = vec![0.0; n.pow(4)];
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        eri[((t * n + u) * n + v) * n + w] = h2e[((t * n + v) * n + u) * n + w];
                    }
                }
            }
        }
        let root = |r: usize| &ci[r * n_det..(r + 1) * n_det];
        let arrays = ["dm1", "dm2", "dm3", "f3ca", "f3ac"];
        for i in 0..nroots {
            for j in 0..nroots {
                let pair = at.join(format!("pair_{i}_{j}"));
                let want = arrays.map(|a| npy(&pair.join(format!("{a}.npy"))).1);
                for width in [n_det, 7] {
                    let (tiles, got) = run_trans_f3(
                        &budget,
                        &gpu,
                        (&alpha, &beta),
                        (root(i), root(j)),
                        &eri,
                        rdm3_scratch_len(n, n_det, width, Parity::None),
                    );
                    let what = format!("{name}, pair ({i}, {j}), width {width}");
                    assert_eq!(tiles, Ok(n_det.div_ceil(width)), "{what}");
                    for ((g, w), array) in got.iter().zip(&want).zip(arrays) {
                        let (err, bar) = if array.starts_with("f3") {
                            (relative(g, w), 1e-12)
                        } else {
                            (off(g, w), 1e-10)
                        };
                        assert!(err < bar, "{what}: {array} off the golden's by {err:e}");
                    }
                }
                pairs += 1;
            }
        }
    }
    // Three SA-2 cases of four pairs and four SA-3 cases of nine.
    assert_eq!(pairs, 3 * 4 + 4 * 9, "every ordered pair");
}

/// One vector for both: on each NEVPT2 golden case, `trans_rdm3_f3`'s dm3,
/// f3ca and f3ac of the case's vector with itself within 1e-13 of the
/// largest element of `rdm3`'s, both in one tile: the same gathers and
/// gemms in the same order, the ca order's fdm2 alone summing the same
/// products in another (the transition's reads dm3 as it stands, `rdm3`'s
/// as its own reverse), a few ulps of an element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_f3_at_bra_equal_ket_is_rdm3s() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in &cases() {
        let n = case.alpha.n_orbitals();
        let n_det = case.ci.len();
        let sets = (&case.alpha, &case.beta);
        let scratch = rdm3_scratch_len(n, n_det, n_det, Parity::None);
        let (_, one) = run(&budget, &gpu, sets, &case.ci, &case.eri, scratch);
        let (tiles, got) = run_trans_f3(
            &budget,
            &gpu,
            sets,
            (&case.ci, &case.ci),
            &case.eri,
            scratch,
        );
        assert_eq!(tiles, Ok(1), "{}: one tile", case.name);
        for ((g, w), what) in got[2..].iter().zip(&one).zip(["dm3", "f3ca", "f3ac"]) {
            let err = relative(g, w);
            assert!(err < 1e-13, "{}: {what} off rdm3's by {err:e}", case.name);
        }
    }
}

/// One vector for both: on each NEVPT2 golden case, `trans_rdm3`'s dm3 of
/// the case's vector with itself within 1e-13 of the largest element of
/// `rdm3`'s, both in one tile.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_at_bra_equal_ket_is_rdm3s_dm3() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in &cases() {
        let n = case.alpha.n_orbitals();
        let n_det = case.ci.len();
        let sets = (&case.alpha, &case.beta);
        let (_, one) = run(
            &budget,
            &gpu,
            sets,
            &case.ci,
            &case.eri,
            rdm3_scratch_len(n, n_det, n_det, Parity::None),
        );
        let (tiles, got) = run_trans(
            &budget,
            &gpu,
            sets,
            (&case.ci, &case.ci),
            trans_scratch(n, n_det, n_det),
        );
        assert_eq!(tiles, Ok(1), "{}: one tile", case.name);
        let err = relative(&got[2], &one[0]);
        assert!(err < 1e-13, "{}: dm3 off rdm3's by {err:e}", case.name);
    }
}

/// Any N_α and N_β: on two random unit vectors and random symmetric
/// `(tu|vw)`, dm1 within 1e-12 of the largest element of
/// `host_trans_rdm1`'s and dm2 and dm3 of `host_trans_rdm3`'s, in one tile
/// and at width 7, over N_α > N_β, N_α < N_β, an empty spin, a full one
/// and one orbital.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_over_open_shells_matches_the_host_oracles() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in [
        (4, 2, 1),
        (4, 1, 3),
        (5, 3, 2),
        (4, 2, 0),
        (4, 4, 2),
        (1, 1, 0),
    ] {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let n_det = alpha.count() * beta.count();
        let mut state = 3276 + (n * 100 + na * 10 + nb) as u64;
        let bra = unit(n_det, &mut state);
        let ket = unit(n_det, &mut state);
        let dm1 = host_trans_rdm1(&alpha, &beta, &bra, &ket);
        let (dm2, dm3) = host_trans_rdm3(&alpha, &beta, &bra, &ket);
        for width in [n_det, 7] {
            let scratch = trans_scratch(n, n_det, width);
            let (tiles, got) = run_trans(&budget, &gpu, (&alpha, &beta), (&bra, &ket), scratch);
            let what = format!("n {n}, ({na}, {nb}), width {width}");
            assert_eq!(tiles, Ok(n_det.div_ceil(width.min(n_det))), "{what}");
            for ((g, w), name) in got
                .iter()
                .zip([&dm1, &dm2, &dm3])
                .zip(["dm1", "dm2", "dm3"])
            {
                let err = relative(g, w);
                assert!(err < 1e-12, "{what}: {name} off the oracle's by {err:e}");
            }
        }
    }
}

/// The transition's refusals, each before anything is enqueued, the
/// outputs keeping their NaNs: a scratch one double short of its fixed
/// regions and a tile of one determinant, and of none, is `Unsupported`; a bra or a ket one short or one long is
/// `InvalidConfig`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_refuses_a_budget_under_one_determinant_and_a_wrong_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (n, na, nb) = (4, 2, 1);
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let n_det = alpha.count() * beta.count();
    let mut state = 76;
    let c = unit(n_det + 1, &mut state);
    let whole = trans_scratch(n, n_det, n_det);
    let fit = &c[..n_det];
    let refusals = [
        (
            fit,
            fit,
            trans_scratch(n, n_det, 1) - 1,
            ErrorKind::Unsupported,
        ),
        (fit, fit, 0, ErrorKind::Unsupported),
        (&c[..n_det - 1], fit, whole, ErrorKind::InvalidConfig),
        (fit, &c[..], whole, ErrorKind::InvalidConfig),
    ];
    for (bra, ket, scratch, kind) in refusals {
        let (tiles, got) = run_trans(&budget, &gpu, (&alpha, &beta), (bra, ket), scratch);
        let what = format!("{} and {} doubles, scratch {scratch}", bra.len(), ket.len());
        assert_eq!(tiles, Err(kind), "{what}");
        assert!(
            got.iter().flatten().all(|x| x.is_nan()),
            "{what}: an output was written"
        );
    }
    // The least scratch that holds one determinant runs, one tile each.
    let (tiles, _) = run_trans(
        &budget,
        &gpu,
        (&alpha, &beta),
        (fit, fit),
        trans_scratch(n, n_det, 1),
    );
    assert_eq!(tiles, Ok(n_det));
}

/// Random real `(tu|vw)` over `n` orbitals, `n⁴`, with no symmetry: the
/// adjoint's bar is by each stored element, so a bar landed on the wrong
/// one of a symmetric pair shows only here.
fn random_tensor(len: usize, state: &mut u64) -> Vec<f64> {
    (0..len).map(|_| uniform(state)).collect()
}

/// One adjoint call's result: the tile count, or the refusal, and
/// `vector_bar` and `eri_bar` as they are after it.
type AdjointRun = (Result<usize, ErrorKind>, Vec<f64>, Vec<f64>);

/// [`rdm3_adjoint`] of `c`, declared `parity`, over `alpha` and `beta` with `eri`, from
/// `dm3_bar` and, when given, the f3 bars with or without the built dm3,
/// at a scratch of `scratch` doubles, the outputs filled with NaN's bytes
/// first, so a refusal shows them untouched.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "the call's own arguments, on the host"
)]
fn run_adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    (c, parity): (&[f64], Parity),
    eri: &[f64],
    dm3_bar: &[f64],
    f3_bars: Option<(&[f64], &[f64], Option<&[f64]>)>,
    scratch: usize,
) -> AdjointRun {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, None);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let (cd, eri_d) = (device(budget, stream, c), device(budget, stream, eri));
    let dm3_bar = device(budget, stream, dm3_bar);
    let f3 = f3_bars.map(|(ca, ac, built)| {
        (
            device(budget, stream, ca),
            device(budget, stream, ac),
            built.map(|d| device(budget, stream, d)),
        )
    });
    let mut vector_bar = budget.device::<f64>(0, c.len().max(1));
    let mut vector_bar = part_mut(&mut vector_bar, 0, c.len());
    let mut eri_bar = budget.device::<f64>(0, eri.len());
    stream.fill(&mut vector_bar, 0xff).unwrap();
    stream.fill(&mut eri_bar, 0xff).unwrap();
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let tiles = rdm3_adjoint(
        gpu,
        (&dev_a, dev_b),
        (&cd, parity),
        &eri_d,
        &dm3_bar,
        f3.as_ref().map(|(ca, ac, built)| {
            (
                part(ca, 0, ca.len()),
                part(ac, 0, ac.len()),
                built.as_ref().map(|d| part(d, 0, d.len())),
            )
        }),
        &mut vector_bar,
        &mut eri_bar,
        &mut work,
    )
    .map_err(|e| e.kind);
    (
        tiles,
        read(budget, stream, &vector_bar),
        read(budget, stream, &eri_bar),
    )
}

/// `⟨bars, tensors⟩` and `Σ |bar| |tensor|`, over the tensors the bars are
/// given for (dm3 alone, or dm3, f3ca and f3ac).
fn contract(bars: &[Vec<f64>], tensors: &[Vec<f64>]) -> (f64, f64) {
    let mut sum = 0.0;
    let mut scale = 0.0;
    for (bar, t) in bars.iter().zip(tensors) {
        for (b, x) in bar.iter().zip(t) {
            sum += b * x;
            scale += (b * x).abs();
        }
    }
    (sum, scale)
}

/// The two active spaces the adjoint's checks run on, (n, N_α, N_β): a
/// closed shell and a doublet.
const ADJOINT_SPACES: [(usize, usize, usize); 2] = [(4, 2, 2), (5, 3, 2)];

/// Along the vector: from a random vector, a random `(tu|vw)` with no
/// symmetry and random bars, `⟨vector_bar, u⟩` along a random unit u
/// against the bars on `(rdm3(c + u) − rdm3(c − u)) / 2`, for dm3's bar
/// alone and for all three, on a closed shell and a doublet, in one tile.
/// The build is quadratic in the vector, so that is the polarization
/// identity, its derivative along u exactly, at any step: no truncation,
/// and the bar is roundoff, 1e-10 of `Σ |bar| |difference|`, the size the
/// summed roundoff scales with.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm3_adjoint_matches_the_difference_along_the_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in ADJOINT_SPACES {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let sets = (&alpha, &beta);
        let n_det = alpha.count() * beta.count();
        let mut state = 3311 + (n * 100 + na * 10 + nb) as u64;
        let c = unit(n_det, &mut state);
        let u = unit(n_det, &mut state);
        let eri = random_tensor(n.pow(4), &mut state);
        let bars: Vec<Vec<f64>> = (0..3)
            .map(|_| random_tensor(n.pow(6), &mut state))
            .collect();
        let at = |s: f64| {
            let x: Vec<f64> = c.iter().zip(&u).map(|(c, u)| c + s * u).collect();
            let (tiles, got) = run(
                &budget,
                &gpu,
                sets,
                &x,
                &eri,
                rdm3_scratch_len(n, n_det, n_det, Parity::None),
            );
            assert_eq!(tiles, Ok(1));
            got
        };
        let (plus, minus) = (at(1.0), at(-1.0));
        let difference: Vec<Vec<f64>> = plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| p.iter().zip(m).map(|(p, m)| (p - m) / 2.0).collect())
            .collect();
        for f3 in [false, true] {
            let given = if f3 { 3 } else { 1 };
            let (want, scale) = contract(&bars[..given], &difference[..given]);
            let (tiles, vector_bar, eri_bar) = run_adjoint(
                &budget,
                &gpu,
                sets,
                (&c, Parity::None),
                &eri,
                &bars[0],
                f3.then(|| (&bars[1][..], &bars[2][..], None)),
                rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, f3),
            );
            let what = format!("n {n}, ({na}, {nb}), f3 {f3}");
            assert_eq!(tiles, Ok(1), "{what}");
            let got: f64 = vector_bar.iter().zip(&u).map(|(b, u)| b * u).sum();
            let err = (got - want).abs() / scale;
            assert!(
                err < 1e-10,
                "{what}: ⟨vector_bar, u⟩ {got:e} against the difference's {want:e}, {err:e} of \
                 {scale:e}"
            );
            if !f3 {
                assert!(
                    eri_bar.iter().all(|&x| x == 0.0),
                    "{what}: eri_bar not zero without the f3 bars"
                );
            }
        }
    }
}

/// Along `(tu|vw)`, by duality: from the same kind of inputs, with all
/// three bars, `⟨eri_bar, δ⟩` along a random δ with no symmetry against
/// the bars on `(rdm3(eri + δ) − rdm3(eri − δ)) / 2`, on a closed shell
/// and a doublet, in one tile, with dm3 summed again over the tiles and
/// with the built dm3 given. f3ca and f3ac are linear in `(tu|vw)` and
/// dm3 does not read it, so the difference is exact in arithmetic and the
/// bar is rounding alone: 1e-12 of `Σ |bar| |difference|`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm3_adjoint_matches_the_difference_along_the_integrals() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in ADJOINT_SPACES {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let sets = (&alpha, &beta);
        let n_det = alpha.count() * beta.count();
        let mut state = 33110 + (n * 100 + na * 10 + nb) as u64;
        let c = unit(n_det, &mut state);
        let eri = random_tensor(n.pow(4), &mut state);
        let delta = random_tensor(n.pow(4), &mut state);
        let bars: Vec<Vec<f64>> = (0..3)
            .map(|_| random_tensor(n.pow(6), &mut state))
            .collect();
        let at = |s: f64| {
            let x: Vec<f64> = eri.iter().zip(&delta).map(|(e, d)| e + s * d).collect();
            run(
                &budget,
                &gpu,
                sets,
                &c,
                &x,
                rdm3_scratch_len(n, n_det, n_det, Parity::None),
            )
            .1
        };
        let (plus, minus) = (at(1.0), at(-1.0));
        let difference: Vec<Vec<f64>> = plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| p.iter().zip(m).map(|(p, m)| (p - m) / 2.0).collect())
            .collect();
        let (want, scale) = contract(&bars, &difference);
        // dm3 summed again over the tiles, and the built one read.
        let built = &plus[0];
        for given in [None, Some(&built[..])] {
            let (tiles, _, eri_bar) = run_adjoint(
                &budget,
                &gpu,
                sets,
                (&c, Parity::None),
                &eri,
                &bars[0],
                Some((&bars[1], &bars[2], given)),
                rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, true),
            );
            let what = format!("n {n}, ({na}, {nb}), built dm3 {}", given.is_some());
            assert_eq!(tiles, Ok(1), "{what}");
            let got: f64 = eri_bar.iter().zip(&delta).map(|(b, d)| b * d).sum();
            let err = (got - want).abs() / scale;
            assert!(
                err < 1e-12,
                "{what}: ⟨eri_bar, δ⟩ {got:e} against the difference's {want:e}, {err:e} of \
                 {scale:e}"
            );
        }
    }
}

/// Tiled against one tile: on the two spaces, with dm3's bar alone and with
/// all three, a scratch of `rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, f3) − 1`
/// doubles gives a tile of one determinant, the count saying so, and
/// `vector_bar` and `eri_bar` within 1e-13 of the largest element of the
/// one tile's: the same products, the bars on R and L2 the tile's own and
/// dm3 and the consume's bar summed across tiles in another grouping, so a
/// few ulps of the largest.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm3_adjoint_in_tiles_of_one_matches_one_tile() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in ADJOINT_SPACES {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let sets = (&alpha, &beta);
        let n_det = alpha.count() * beta.count();
        let mut state = 331_100 + (n * 100 + na * 10 + nb) as u64;
        let c = unit(n_det, &mut state);
        let eri = random_tensor(n.pow(4), &mut state);
        let bars: Vec<Vec<f64>> = (0..3)
            .map(|_| random_tensor(n.pow(6), &mut state))
            .collect();
        for f3 in [false, true] {
            let f3_bars = f3.then(|| (&bars[1][..], &bars[2][..], None));
            let whole = rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, f3);
            let (_, v_one, e_one) = run_adjoint(
                &budget,
                &gpu,
                sets,
                (&c, Parity::None),
                &eri,
                &bars[0],
                f3_bars,
                whole,
            );
            let narrow = rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, f3) - 1;
            let (tiles, v, e) = run_adjoint(
                &budget,
                &gpu,
                sets,
                (&c, Parity::None),
                &eri,
                &bars[0],
                f3_bars,
                narrow,
            );
            let what = format!("n {n}, ({na}, {nb}), f3 {f3}");
            assert_eq!(tiles, Ok(n_det), "{what}");
            for (got, one, name) in [(&v, &v_one, "vector_bar"), (&e, &e_one, "eri_bar")] {
                let err = if one.iter().all(|&x| x == 0.0) {
                    off(got, one)
                } else {
                    relative(got, one)
                };
                assert!(err < 1e-13, "{what}: {name} off one tile's by {err:e}");
            }
        }
    }
}

/// The adjoint's refusals, each before anything is enqueued, the outputs
/// keeping their NaNs, with dm3's bar alone and with all three: a scratch
/// of `rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, f3) − 1` doubles is `Unsupported`, a
/// vector one short `InvalidConfig`; and that least scratch runs, one tile
/// a determinant.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm3_adjoint_refuses_a_budget_under_one_determinant_and_a_wrong_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (n, na, nb) = (4, 2, 1);
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let sets = (&alpha, &beta);
    let n_det = alpha.count() * beta.count();
    let mut state = 3311;
    let c = unit(n_det, &mut state);
    let eri = random_tensor(n.pow(4), &mut state);
    let bars: Vec<Vec<f64>> = (0..3)
        .map(|_| random_tensor(n.pow(6), &mut state))
        .collect();
    for f3 in [false, true] {
        let f3_bars = f3.then(|| (&bars[1][..], &bars[2][..], None));
        let least = rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, f3);
        for (v, scratch, kind) in [
            (&c[..], least - 1, ErrorKind::Unsupported),
            (&c[..n_det - 1], least, ErrorKind::InvalidConfig),
        ] {
            let (tiles, vector_bar, eri_bar) = run_adjoint(
                &budget,
                &gpu,
                sets,
                (v, Parity::None),
                &eri,
                &bars[0],
                f3_bars,
                scratch,
            );
            let what = format!("f3 {f3}, {} doubles, scratch {scratch}", v.len());
            assert_eq!(tiles, Err(kind), "{what}");
            assert!(
                vector_bar.iter().chain(&eri_bar).all(|x| x.is_nan()),
                "{what}: an output was written"
            );
        }
        let (tiles, _, _) = run_adjoint(
            &budget,
            &gpu,
            sets,
            (&c, Parity::None),
            &eri,
            &bars[0],
            f3_bars,
            least,
        );
        assert_eq!(tiles, Ok(n_det), "f3 {f3}: the least scratch");
    }
}

/// One transition adjoint call's result: the tile count, or the refusal,
/// and `bra_bar` and `ket_bar` as they are after it.
type TransAdjointRun = (Result<usize, ErrorKind>, Vec<f64>, Vec<f64>);

/// [`trans_rdm3_adjoint`] of `bra` and `ket`, declared `parity`, over `alpha` and `beta` from
/// `dm3_bar`, at a scratch of `scratch` doubles, the outputs filled with
/// NaN's bytes first, so a refusal shows them untouched.
fn run_trans_adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    (bra, ket): (&[f64], &[f64]),
    parity: (Parity, Parity),
    dm3_bar: &[f64],
    scratch: usize,
) -> TransAdjointRun {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, None);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let (bra_d, ket_d) = (device(budget, stream, bra), device(budget, stream, ket));
    let dm3_bar = device(budget, stream, dm3_bar);
    let mut bars = [bra.len(), ket.len()].map(|len| budget.device::<f64>(0, len));
    for b in &mut bars {
        stream.fill(b, 0xff).unwrap();
    }
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let [bra_bar, ket_bar] = &mut bars;
    let tiles = trans_rdm3_adjoint(
        gpu,
        (&dev_a, dev_b),
        (&bra_d, &ket_d),
        parity,
        &dm3_bar,
        (bra_bar, ket_bar),
        &mut work,
    )
    .map_err(|e| e.kind);
    let [bra_bar, ket_bar] = bars.map(|b| read(budget, stream, &b));
    (tiles, bra_bar, ket_bar)
}

/// By duality: from a random bra, ket and direction d and a random dm3
/// bar, `⟨dm3̄, dm3(d, ket)⟩` against `d · bra_bar` and
/// `⟨dm3̄, dm3(bra, d)⟩` against `d · ket_bar`, dm3 `trans_rdm3`'s, on a
/// closed shell and a doublet, in one tile and in tiles of one
/// determinant (a scratch of `rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, false) − 1`
/// doubles, the count saying so). dm3 is linear in the bra and in the ket,
/// so each pair is equal in arithmetic and the bar is rounding alone,
/// 1e-12 of `Σ |bar| |dm3|`, the size the summed roundoff scales with.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_adjoint_is_dual_to_trans_rdm3() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in ADJOINT_SPACES {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let sets = (&alpha, &beta);
        let n_det = alpha.count() * beta.count();
        let mut state = 3313 + (n * 100 + na * 10 + nb) as u64;
        let bra = unit(n_det, &mut state);
        let ket = unit(n_det, &mut state);
        let d = unit(n_det, &mut state);
        let dm3_bar = random_tensor(n.pow(6), &mut state);
        let dm3 = |(b, k): (&[f64], &[f64])| {
            let (tiles, [_, _, dm3]) =
                run_trans(&budget, &gpu, sets, (b, k), trans_scratch(n, n_det, n_det));
            assert_eq!(tiles, Ok(1));
            dm3
        };
        let along_bra = contract(std::slice::from_ref(&dm3_bar), &[dm3((&d, &ket))]);
        let along_ket = contract(std::slice::from_ref(&dm3_bar), &[dm3((&bra, &d))]);
        for (scratch, want_tiles) in [
            (
                rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, false),
                1,
            ),
            (
                rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, false) - 1,
                n_det,
            ),
        ] {
            let (tiles, bra_bar, ket_bar) = run_trans_adjoint(
                &budget,
                &gpu,
                sets,
                (&bra, &ket),
                (Parity::None, Parity::None),
                &dm3_bar,
                scratch,
            );
            let what = format!("n {n}, ({na}, {nb}), scratch {scratch}");
            assert_eq!(tiles, Ok(want_tiles), "{what}");
            for (bar, (want, scale), name) in [
                (&bra_bar, along_bra, "bra_bar"),
                (&ket_bar, along_ket, "ket_bar"),
            ] {
                let got: f64 = bar.iter().zip(&d).map(|(b, d)| b * d).sum();
                let err = (got - want).abs() / scale;
                assert!(
                    err < 1e-12,
                    "{what}: ⟨d, {name}⟩ {got:e} against ⟨dm3̄, dm3⟩'s {want:e}, {err:e} of \
                     {scale:e}"
                );
            }
        }
    }
}

/// At bra = ket = c: `bra_bar + ket_bar` against `rdm3_adjoint`'s
/// `vector_bar` from the same dm3 bar without the f3 bars, on a closed
/// shell and a doublet, in one tile, within 1e-12 of the latter's largest
/// element. The same products, the gather's transpose summing R's and L2's
/// bars into one accumulator there and into two here, so a few ulps.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_adjoint_at_bra_equal_ket_sums_to_rdm3_adjoints() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in ADJOINT_SPACES {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let sets = (&alpha, &beta);
        let n_det = alpha.count() * beta.count();
        let mut state = 33130 + (n * 100 + na * 10 + nb) as u64;
        let c = unit(n_det, &mut state);
        let eri = random_tensor(n.pow(4), &mut state);
        let dm3_bar = random_tensor(n.pow(6), &mut state);
        let scratch = rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, false);
        let (tiles, one, _) = run_adjoint(
            &budget,
            &gpu,
            sets,
            (&c, Parity::None),
            &eri,
            &dm3_bar,
            None,
            scratch,
        );
        assert_eq!(tiles, Ok(1));
        let (tiles, bra_bar, ket_bar) = run_trans_adjoint(
            &budget,
            &gpu,
            sets,
            (&c, &c),
            (Parity::None, Parity::None),
            &dm3_bar,
            scratch,
        );
        let what = format!("n {n}, ({na}, {nb})");
        assert_eq!(tiles, Ok(1), "{what}");
        let sum: Vec<f64> = bra_bar.iter().zip(&ket_bar).map(|(b, k)| b + k).collect();
        let err = relative(&sum, &one);
        assert!(
            err < 1e-12,
            "{what}: bra_bar + ket_bar off vector_bar by {err:e}"
        );
    }
}

/// The transition adjoint's refusals, each before anything is enqueued,
/// the outputs keeping their NaNs: a scratch of
/// `rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, false) − 1` doubles is `Unsupported`,
/// a bra or a ket one short `InvalidConfig`; and that least scratch runs,
/// one tile a determinant.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_adjoint_refuses_a_budget_under_one_determinant_and_a_wrong_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (n, na, nb) = (4, 2, 1);
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let sets = (&alpha, &beta);
    let n_det = alpha.count() * beta.count();
    let mut state = 3313;
    let bra = unit(n_det, &mut state);
    let ket = unit(n_det, &mut state);
    let dm3_bar = random_tensor(n.pow(6), &mut state);
    let least = rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, false);
    for (b, k, scratch, kind) in [
        (&bra[..], &ket[..], least - 1, ErrorKind::Unsupported),
        (&bra[..n_det - 1], &ket[..], least, ErrorKind::InvalidConfig),
        (&bra[..], &ket[..n_det - 1], least, ErrorKind::InvalidConfig),
    ] {
        let (tiles, bra_bar, ket_bar) = run_trans_adjoint(
            &budget,
            &gpu,
            sets,
            (b, k),
            (Parity::None, Parity::None),
            &dm3_bar,
            scratch,
        );
        let what = format!("{} and {} doubles, scratch {scratch}", b.len(), k.len());
        assert_eq!(tiles, Err(kind), "{what}");
        assert!(
            bra_bar.iter().chain(&ket_bar).all(|x| x.is_nan()),
            "{what}: an output was written"
        );
    }
    let (tiles, _, _) = run_trans_adjoint(
        &budget,
        &gpu,
        sets,
        (&bra, &ket),
        (Parity::None, Parity::None),
        &dm3_bar,
        least,
    );
    assert_eq!(tiles, Ok(n_det), "the least scratch");
}

/// The adjoints over the spin-swap triangle: at CAS(6,6), 20 strings a
/// spin, 400 determinants and a triangle of 210, with a random `(tu|vw)`
/// of no symmetry and random bars, on random vectors of each parity,
/// [`rdm3_adjoint`] declared even or odd, with dm3's bar alone and with all
/// three, and [`trans_rdm3_adjoint`] between two vectors of one parity,
/// against the same calls declared with no parity, the full walk, in one
/// tile and at width 7: `vector_bar` and `eri_bar`, and `bra_bar` and
/// `ket_bar`, within 1e-10 of each one's largest element (the milestone's
/// bar; the fold sums the same products in another order and grouping and
/// halves them in the mirror, a few ulps, as the prototype measured 9.6e-15
/// at CAS(12,12)), the tile counts the triangle's. Then the folded
/// adjoints against the folded forwards by the dot product along a
/// direction of the vectors' parity, with all three bars: `⟨vector_bar,
/// u⟩` against the bars on `(rdm3(c + u) − rdm3(c − u)) / 2`, the
/// polarization identity, exact at any step, and `⟨bra_bar, d⟩` and
/// `⟨ket_bar, d⟩` against `⟨dm3̄, dm3(d, ket)⟩` and `⟨dm3̄, dm3(bra, d)⟩`,
/// dm3 linear in each: rounding alone, 1e-10 of `Σ |bar| |tensor|`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folded_adjoints_match_the_full_walk() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let set = StringSet::new(6, 3).unwrap();
    let sets = (&set, &set);
    let (n, m) = (6_usize, set.count());
    let (n_det, n_tri) = (m * m, m * (m + 1) / 2);
    let mut state = 4666;
    let eri = random_tensor(n.pow(4), &mut state);
    let bars: Vec<Vec<f64>> = (0..3)
        .map(|_| random_tensor(n.pow(6), &mut state))
        .collect();
    let none = (Parity::None, Parity::None);
    let check = |what: &str, got: &[f64], want: &[f64], name: &str| {
        let err = relative(got, want);
        assert!(err < 1e-10, "{what}: {name} off the full walk's by {err:e}");
    };
    for (name, sign, parity) in [("even", 1.0, Parity::Even), ("odd", -1.0, Parity::Odd)] {
        let c = of_parity(m, sign, &mut state);
        let c2 = of_parity(m, sign, &mut state);
        let u = of_parity(m, sign, &mut state);
        let both = (parity, parity);
        for width in [n_det, 7] {
            let tiles = Ok(n_tri.div_ceil(width.min(n_tri)));
            for f3 in [false, true] {
                let what = format!("rdm3_adjoint {name}, width {width}, f3 {f3}");
                let f3_bars = f3.then(|| (&bars[1][..], &bars[2][..], None));
                let scratch = rdm3_adjoint_scratch_len(n, n_det, width, parity, f3);
                let (_, v_want, e_want) = run_adjoint(
                    &budget,
                    &gpu,
                    sets,
                    (&c, Parity::None),
                    &eri,
                    &bars[0],
                    f3_bars,
                    rdm3_adjoint_scratch_len(n, n_det, width, Parity::None, f3),
                );
                let (got_tiles, v, e) = run_adjoint(
                    &budget,
                    &gpu,
                    sets,
                    (&c, parity),
                    &eri,
                    &bars[0],
                    f3_bars,
                    scratch,
                );
                assert_eq!(got_tiles, tiles, "{what}");
                check(&what, &v, &v_want, "vector_bar");
                if f3 {
                    check(&what, &e, &e_want, "eri_bar");
                } else {
                    assert!(e.iter().all(|&x| x == 0.0), "{what}: eri_bar not zero");
                }
            }
            let what = format!("trans_rdm3_adjoint {name}, width {width}");
            let scratch = rdm3_adjoint_scratch_len(n, n_det, width, Parity::None, false);
            let (_, bra_want, ket_want) =
                run_trans_adjoint(&budget, &gpu, sets, (&c, &c2), none, &bars[0], scratch);
            let (got_tiles, bra_bar, ket_bar) =
                run_trans_adjoint(&budget, &gpu, sets, (&c, &c2), both, &bars[0], scratch);
            assert_eq!(got_tiles, tiles, "{what}");
            check(&what, &bra_bar, &bra_want, "bra_bar");
            check(&what, &ket_bar, &ket_want, "ket_bar");
        }
        // (b): the folded adjoints against the folded forwards.
        let what = format!("rdm3_adjoint {name} along u");
        let at = |s: f64| {
            let x: Vec<f64> = c.iter().zip(&u).map(|(c, u)| c + s * u).collect();
            let scratch = rdm3_scratch_len(n, n_det, n_det, parity);
            let (tiles, got) = run_as(&budget, &gpu, sets, (&x, parity), &eri, scratch);
            assert_eq!(tiles, Ok(1), "{what}");
            got
        };
        let (plus, minus) = (at(1.0), at(-1.0));
        let difference: Vec<Vec<f64>> = plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| p.iter().zip(m).map(|(p, m)| (p - m) / 2.0).collect())
            .collect();
        let (want, scale) = contract(&bars, &difference);
        let (_, vector_bar, _) = run_adjoint(
            &budget,
            &gpu,
            sets,
            (&c, parity),
            &eri,
            &bars[0],
            Some((&bars[1][..], &bars[2][..], None)),
            rdm3_adjoint_scratch_len(n, n_det, n_det, parity, true),
        );
        let got: f64 = vector_bar.iter().zip(&u).map(|(b, u)| b * u).sum();
        let err = (got - want).abs() / scale;
        assert!(
            err < 1e-10,
            "{what}: {got:e} against the difference's {want:e}, {err:e} of {scale:e}"
        );
        let dm3 = |(b, k): (&[f64], &[f64])| {
            let scratch = trans_scratch(n, n_tri, n_det);
            let (tiles, [_, _, dm3]) =
                run_trans_as(&budget, &gpu, (sets, None), (b, k), both, scratch);
            assert_eq!(tiles, Ok(1), "trans_rdm3 {name}");
            dm3
        };
        let dm3_bar = std::slice::from_ref(&bars[0]);
        let along_bra = contract(dm3_bar, &[dm3((&u, &c2))]);
        let along_ket = contract(dm3_bar, &[dm3((&c, &u))]);
        let scratch = rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, false);
        let (_, bra_bar, ket_bar) =
            run_trans_adjoint(&budget, &gpu, sets, (&c, &c2), both, &bars[0], scratch);
        for (bar, (want, scale), which) in [
            (&bra_bar, along_bra, "bra_bar"),
            (&ket_bar, along_ket, "ket_bar"),
        ] {
            let got: f64 = bar.iter().zip(&u).map(|(b, u)| b * u).sum();
            let err = (got - want).abs() / scale;
            assert!(
                err < 1e-10,
                "trans_rdm3_adjoint {name}: ⟨{which}, u⟩ {got:e} against {want:e}, {err:e} of \
                 {scale:e}"
            );
        }
    }
}

/// One transition adjoint with the f3 bars: the tile count, or the
/// refusal, and `bra_bar`, `ket_bar` and `eri_bar` as they are after it.
type TransF3AdjointRun = (Result<usize, ErrorKind>, [Vec<f64>; 3]);

/// [`trans_rdm3_f3_adjoint`] of `bra` and `ket`, declared with no parity,
/// over `alpha` and `beta` with `eri`, from `bars` (dm3's, f3ca's and
/// f3ac's) and the built dm3 when given, at a scratch of `scratch` doubles,
/// the outputs filled with NaN's bytes first, so a refusal shows them
/// untouched.
#[allow(
    clippy::too_many_arguments,
    reason = "the call's own arguments, on the host"
)]
fn run_trans_f3_adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    (bra, ket): (&[f64], &[f64]),
    eri: &[f64],
    bars: &[Vec<f64>],
    built: Option<&[f64]>,
    scratch: usize,
) -> TransF3AdjointRun {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, None);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let (bra_d, ket_d) = (device(budget, stream, bra), device(budget, stream, ket));
    let eri_d = device(budget, stream, eri);
    let [dm3_bar, ca, ac] = [0, 1, 2].map(|i| device(budget, stream, &bars[i]));
    let built = built.map(|d| device(budget, stream, d));
    let mut outs =
        [bra.len().max(1), ket.len().max(1), eri.len()].map(|len| budget.device::<f64>(0, len));
    for o in &mut outs {
        stream.fill(o, 0xff).unwrap();
    }
    let mut work = budget.device::<f64>(0, scratch.max(1));
    let mut work = part_mut(&mut work, 0, scratch);
    let [bra_bar, ket_bar, eri_bar] = &mut outs;
    let mut bra_bar = part_mut(bra_bar, 0, bra.len());
    let mut ket_bar = part_mut(ket_bar, 0, ket.len());
    let tiles = trans_rdm3_f3_adjoint(
        gpu,
        (&dev_a, dev_b),
        (&bra_d, &ket_d),
        (Parity::None, Parity::None),
        &eri_d,
        &dm3_bar,
        (
            part(&ca, 0, ca.len()),
            part(&ac, 0, ac.len()),
            built.as_ref().map(|d| part(d, 0, d.len())),
        ),
        (&mut bra_bar, &mut ket_bar),
        eri_bar,
        &mut work,
    )
    .map_err(|e| e.kind);
    let got = [
        read(budget, stream, &bra_bar),
        read(budget, stream, &ket_bar),
        read(budget, stream, &*eri_bar),
    ];
    (tiles, got)
}

/// By duality, `⟨Jᵀw, v⟩ = ⟨w, Jv⟩`: from a random bra, ket and `(tu|vw)`
/// with no symmetry, random bars w on dm3, f3ca and f3ac, and a random
/// direction v = (v_bra, v_ket, δ), `trans_rdm3_f3_adjoint`'s
/// `⟨bra_bar, v_bra⟩ + ⟨ket_bar, v_ket⟩ + ⟨eri_bar, δ⟩` against w on
/// `trans_rdm3_f3` at (v_bra, ket) and at (bra, v_ket) and on its f3s at
/// (bra, ket) over δ: the build is bilinear in (bra, ket) and linear in
/// `(tu|vw)`, dm3 not reading it, so the forward is its own tangent and the
/// two sides are equal in arithmetic. On CAS(4,4) and on (5, 3, 2), N_α ≠
/// N_β, in one tile with dm3 summed again and with the built dm3 given, and
/// in tiles of one determinant (a scratch of
/// `rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, true) − 1`
/// doubles, the count saying so). The bar is the products' rounding over
/// the `n⁶` sums, 1e-12 relative to the larger side.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_f3_adjoint_is_dual_to_trans_rdm3_f3() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, na, nb) in ADJOINT_SPACES {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let sets = (&alpha, &beta);
        let n_det = alpha.count() * beta.count();
        let mut state = 4867 + (n * 100 + na * 10 + nb) as u64;
        let bra = unit(n_det, &mut state);
        let ket = unit(n_det, &mut state);
        let eri = random_tensor(n.pow(4), &mut state);
        let bars: Vec<Vec<f64>> = (0..3)
            .map(|_| random_tensor(n.pow(6), &mut state))
            .collect();
        let v_bra = unit(n_det, &mut state);
        let v_ket = unit(n_det, &mut state);
        let delta = random_tensor(n.pow(4), &mut state);
        let forward = |(b, k): (&[f64], &[f64]), e: &[f64]| {
            let scratch = rdm3_scratch_len(n, n_det, n_det, Parity::None);
            let (tiles, [_, _, dm3, f3ca, f3ac]) =
                run_trans_f3(&budget, &gpu, sets, (b, k), e, scratch);
            assert_eq!(tiles, Ok(1));
            [dm3, f3ca, f3ac]
        };
        let [built, _, _] = forward((&bra, &ket), &eri);
        let mut want = contract(&bars, &forward((&v_bra, &ket), &eri)).0;
        want += contract(&bars, &forward((&bra, &v_ket), &eri)).0;
        // The f3s alone are linear in (tu|vw); dm3 does not read it.
        want += contract(&bars[1..], &forward((&bra, &ket), &delta)[1..]).0;
        for (scratch, given, want_tiles) in [
            (
                rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, true),
                None,
                1,
            ),
            (
                rdm3_adjoint_scratch_len(n, n_det, n_det, Parity::None, true),
                Some(&built[..]),
                1,
            ),
            (
                rdm3_adjoint_scratch_len(n, n_det, 2, Parity::None, true) - 1,
                None,
                n_det,
            ),
        ] {
            let (tiles, [bra_bar, ket_bar, eri_bar]) = run_trans_f3_adjoint(
                &budget,
                &gpu,
                sets,
                (&bra, &ket),
                &eri,
                &bars,
                given,
                scratch,
            );
            let what = format!(
                "n {n}, ({na}, {nb}), scratch {scratch}, built dm3 {}",
                given.is_some()
            );
            assert_eq!(tiles, Ok(want_tiles), "{what}");
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let got = dot(&bra_bar, &v_bra) + dot(&ket_bar, &v_ket) + dot(&eri_bar, &delta);
            let err = (got - want).abs() / got.abs().max(want.abs());
            assert!(
                err < 1e-12,
                "{what}: ⟨Jᵀw, v⟩ {got:e} against ⟨w, Jv⟩ {want:e}, {err:e} relative"
            );
        }
    }
}

/// The transition f3 adjoint's refusals, each before anything is enqueued,
/// the outputs keeping their NaNs: a scratch of
/// `rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, true) − 1` doubles
/// is `Unsupported`, a bra or a ket one short `InvalidConfig`; and that
/// least scratch runs, one tile a determinant.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_f3_adjoint_refuses_a_budget_under_one_determinant_and_a_wrong_vector() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (n, na, nb) = (4, 2, 1);
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let sets = (&alpha, &beta);
    let n_det = alpha.count() * beta.count();
    let mut state = 48670;
    let bra = unit(n_det, &mut state);
    let ket = unit(n_det, &mut state);
    let eri = random_tensor(n.pow(4), &mut state);
    let bars: Vec<Vec<f64>> = (0..3)
        .map(|_| random_tensor(n.pow(6), &mut state))
        .collect();
    let least = rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, true);
    for (b, k, scratch, kind) in [
        (&bra[..], &ket[..], least - 1, ErrorKind::Unsupported),
        (&bra[..n_det - 1], &ket[..], least, ErrorKind::InvalidConfig),
        (&bra[..], &ket[..n_det - 1], least, ErrorKind::InvalidConfig),
    ] {
        let (tiles, outs) =
            run_trans_f3_adjoint(&budget, &gpu, sets, (b, k), &eri, &bars, None, scratch);
        let what = format!("{} and {} doubles, scratch {scratch}", b.len(), k.len());
        assert_eq!(tiles, Err(kind), "{what}");
        assert!(
            outs.iter().flatten().all(|x| x.is_nan()),
            "{what}: an output was written"
        );
    }
    let (tiles, _) =
        run_trans_f3_adjoint(&budget, &gpu, sets, (&bra, &ket), &eri, &bars, None, least);
    assert_eq!(tiles, Ok(n_det), "the least scratch");
}

/// A RAS space's spec: n, (N_α, N_β), `ras = [n1, n2, n3]` and
/// (`max_holes`, `max_electrons`).
type RasSpec = (usize, (usize, usize), [usize; 3], (usize, usize));

/// The four RAS spaces of the RASPT2 goldens, typed in from their specs. The first three bind; the last, at limits RAS1's one
/// orbital and RAS3's one cannot reach, does not.
const RAS_SPACES: [RasSpec; 4] = [
    (4, (2, 2), [1, 2, 1], (1, 1)),
    (4, (2, 1), [1, 1, 2], (1, 1)),
    (6, (3, 3), [2, 2, 2], (2, 2)),
    (4, (2, 2), [1, 2, 1], (2, 2)),
];

/// A RAS space: its two sets, built at one more hole and electron than its
/// limits, the space and its extended space over them, and the CAS
/// sector's sets of the same orbitals and electrons.
struct Ras {
    alpha: StringSet,
    beta: StringSet,
    space: Space,
    extended: Space,
    cas: (StringSet, StringSet),
}

impl Ras {
    /// One of [`RAS_SPACES`].
    fn new((n, (na, nb), [n1, _, n3], (holes, electrons)): RasSpec) -> Self {
        let set = |e| StringSet::restricted(n, e, n1, n3, holes + 1, electrons + 1).unwrap();
        let (alpha, beta) = (set(na), set(nb));
        let space = Space::new(&alpha, &beta, holes, electrons).unwrap();
        let extended = Space::new(&alpha, &beta, holes + 1, electrons + 1).unwrap();
        let cas = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        Ras {
            alpha,
            beta,
            space,
            extended,
            cas,
        }
    }

    /// The sets and the spaces, as [`run_trans_as`] takes them.
    fn device(&self) -> ((&StringSet, &StringSet), Option<(&Space, &Space)>) {
        (
            (&self.alpha, &self.beta),
            Some((&self.space, &self.extended)),
        )
    }

    /// The sets and the space, as the oracles take them.
    fn oracle(&self) -> (&StringSet, &StringSet, &Space) {
        (&self.alpha, &self.beta, &self.space)
    }

    /// `c`, a vector of the space, in the CAS sector's full layout.
    fn embed(&self, c: &[f64]) -> Vec<f64> {
        oracles::space::embed(self.oracle(), (&self.cas.0, &self.cas.1), c)
    }
}

/// Over the three binding RAS spaces: the transition dm1, dm2 and dm3 of two
/// seeded random unit vectors of the space, in both orders, and of one with
/// itself, within 1e-12 of the largest element of the host's operator
/// products over the whole CAS sector on the embedded vectors
/// (`host_trans_rdm1`, `host_trans_rdm3`), in one tile and at seven
/// extended rows a tile. The bar: each element is a sum of O(1) products
/// over at most 400 determinants, summed by the tiles' gemm in one order and
/// by the oracle in another, so ~1e-15 a term (`experimental/ras/raspt2/
/// rdm.py` measured 7.8e-16); an intermediate the extended space missed
/// would miss by O(0.1), as the planted case shows.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_over_a_ras_space_matches_the_cas_sectors_products() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for spec in &RAS_SPACES[..3] {
        let ras = Ras::new(*spec);
        let n = spec.0;
        let (dim, ext) = (ras.space.dimension(), ras.extended.dimension());
        let mut state = 5699 + (spec.2[0] * 100 + spec.2[2] * 10 + spec.1.1) as u64;
        let b = unit(dim, &mut state);
        let k = unit(dim, &mut state);
        for (bra, ket, order) in [(&b, &k, "b, k"), (&k, &b, "k, b"), (&b, &b, "b, b")] {
            let (fb, fk) = (ras.embed(bra), ras.embed(ket));
            let (cas_a, cas_b) = (&ras.cas.0, &ras.cas.1);
            let dm1 = host_trans_rdm1(cas_a, cas_b, &fb, &fk);
            let (dm2, dm3) = host_trans_rdm3(cas_a, cas_b, &fb, &fk);
            for width in [ext, 7] {
                let scratch = trans_scratch(n, ext, width);
                let none = (Parity::None, Parity::None);
                let (tiles, got) =
                    run_trans_as(&budget, &gpu, ras.device(), (bra, ket), none, scratch);
                let what = format!("{spec:?} ({order}), width {width}");
                assert_eq!(tiles, Ok(ext.div_ceil(width.min(ext))), "{what}");
                for ((g, w), name) in got
                    .iter()
                    .zip([&dm1, &dm2, &dm3])
                    .zip(["dm1", "dm2", "dm3"])
                {
                    let err = relative(g, w);
                    assert!(
                        err < 1e-12,
                        "{what}: {name} off the CAS sector's by {err:e}"
                    );
                }
            }
        }
    }
}

/// At limits that do not bind, [1, 2, 1] at two holes and two electrons
/// with (2, 2) electrons: the RAS path, its sets of five classes and its
/// space of many blocks, within 1e-12 of the largest element of the CAS
/// path's dm1, dm2 and dm3 over the same two seeded vectors, each in its
/// own layout. The space holds every determinant, so the two are the same
/// sums over other row orders, roundoff apart.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm3_over_a_ras_space_that_does_not_bind_is_the_cas_paths() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let spec = RAS_SPACES[3];
    let ras = Ras::new(spec);
    let n = spec.0;
    let cas_det = ras.cas.0.count() * ras.cas.1.count();
    let (dim, ext) = (ras.space.dimension(), ras.extended.dimension());
    assert_eq!((dim, ext), (cas_det, cas_det), "the limits do not bind");
    assert!(ras.space.blocks().len() > 1, "the RAS path, not one block");
    let mut state = 56_990;
    let (b, k) = (unit(dim, &mut state), unit(dim, &mut state));
    let none = (Parity::None, Parity::None);
    let (tiles, got) = run_trans_as(
        &budget,
        &gpu,
        ras.device(),
        (&b, &k),
        none,
        trans_scratch(n, ext, ext),
    );
    assert_eq!(tiles, Ok(1));
    let cas = ((&ras.cas.0, &ras.cas.1), None);
    let (fb, fk) = (ras.embed(&b), ras.embed(&k));
    let scratch = trans_scratch(n, cas_det, cas_det);
    let (cas_tiles, want) = run_trans_as(&budget, &gpu, cas, (&fb, &fk), none, scratch);
    assert_eq!(cas_tiles, Ok(1));
    for ((g, w), name) in got.iter().zip(&want).zip(["dm1", "dm2", "dm3"]) {
        let err = relative(g, w);
        assert!(err < 1e-12, "{name} off the CAS path's by {err:e}");
    }
}

/// Planted: on [1, 2, 1] at one hole and one electron, dm2 with its
/// intermediate cut to the space itself, reach 0
/// (`oracles::space::host_trans_dm2_within_the_space`), misses the device's
/// dm2 of a seeded random vector by more than 1e-2 of its largest element
/// (`experimental/ras/raspt2/rdm.py` measured 0.26 on its vector), ten
/// orders past the bar the extended space meets: the reach the rows take is
/// what holds the result, and nothing in the crate can switch it off.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dm2_with_its_intermediate_within_the_space_misses() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let spec = RAS_SPACES[0];
    let ras = Ras::new(spec);
    let (dim, ext) = (ras.space.dimension(), ras.extended.dimension());
    let mut state = 56_991;
    let c = unit(dim, &mut state);
    let none = (Parity::None, Parity::None);
    let scratch = trans_scratch(spec.0, ext, ext);
    let (tiles, [_, dm2, _]) = run_trans_as(&budget, &gpu, ras.device(), (&c, &c), none, scratch);
    assert_eq!(tiles, Ok(1));
    let fc = ras.embed(&c);
    let cas = (&ras.cas.0, &ras.cas.1);
    let within = oracles::space::host_trans_dm2_within_the_space(ras.oracle(), cas, &fc, &fc);
    let miss = relative(&within, &dm2);
    assert!(miss > 1e-2, "reach 0 misses by only {miss:e}");
}

/// Over a restricted space the builds [`trans_rdm3`] alone covers refuse:
/// `rdm3` and `trans_rdm3_adjoint` are `Unsupported`, before anything is
/// enqueued, their outputs keeping their NaNs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_f3_builds_and_the_adjoints_refuse_a_ras_space() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let ras = Ras::new(RAS_SPACES[0]);
    let ((alpha, beta), spaces) = ras.device();
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev = strings(&budget, stream, lease.device(0, span_a), alpha, spaces);
    assert_eq!(alpha.count(), beta.count(), "one copy for both spins");
    let n = alpha.n_orbitals();
    let (dim, ext) = (ras.space.dimension(), ras.extended.dimension());
    let mut state = 56_992;
    let c = device(&budget, stream, &unit(dim, &mut state));
    let eri = device(&budget, stream, &random_eri(n, &mut state));
    let mut out = [0; 3].map(|_| budget.device::<f64>(0, n.pow(6)));
    let mut bars = [0; 2].map(|_| budget.device::<f64>(0, dim));
    for o in &mut out {
        stream.fill(o, 0xff).unwrap();
    }
    for o in &mut bars {
        stream.fill(o, 0xff).unwrap();
    }
    let len = rdm3_scratch_len(n, ext, ext, Parity::None).max(rdm3_adjoint_scratch_len(
        n,
        ext,
        ext,
        Parity::None,
        false,
    ));
    let mut work = budget.device::<f64>(0, len);
    let [dm3, f3ca, f3ac] = &mut out;
    let got = rdm3(
        &gpu,
        (&dev, &dev),
        (&c, Parity::None),
        &eri,
        dm3,
        f3ca,
        f3ac,
        &mut work,
    );
    assert_eq!(got.map_err(|e| e.kind), Err(ErrorKind::Unsupported), "rdm3");
    let [bra_bar, ket_bar] = &mut bars;
    let none = (Parity::None, Parity::None);
    let got = trans_rdm3_adjoint(
        &gpu,
        (&dev, &dev),
        (&c, &c),
        none,
        &*dm3,
        (bra_bar, ket_bar),
        &mut work,
    );
    assert_eq!(
        got.map_err(|e| e.kind),
        Err(ErrorKind::Unsupported),
        "trans_rdm3_adjoint"
    );
    for (o, name) in out
        .iter()
        .chain(&bars)
        .zip(["dm3", "f3ca", "f3ac", "bra_bar", "ket_bar"])
    {
        assert!(
            read(&budget, stream, o).iter().all(|x| x.is_nan()),
            "{name} was written"
        );
    }
}
