//! `fb_ci::sigma::Sigma` over a restricted space on GPU 0 (tier 4): σ,
//! diag(H) and the 1-RDM against the host oracles over the space
//! (`oracles/space.rs`), σ and diag(H) against the masked
//! `fci.direct_spin1` of `ras_direct_spin1.json`, and a space no limit
//! restricts against the CAS path through the element map.
//!
//! The bars, by analysis (`docs/rasscf.md`, "The bars"): against the
//! oracles and the CAS path, 1e-12 of the largest element, since each sums
//! the same terms of order one in another order, a few hundred a
//! determinant at most, so the difference is roundoff, ~1e-15 a term;
//! against the fixture, 1e-10, `contract_2e`'s and `make_hdiag`'s
//! integrals and sums through PySCF's own `absorb_h1e`, roundoff of the
//! two codes' different intermediates on numbers of order ten.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod oracles;

use fb_ci::sigma::{Layout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout as Scratch, Ledger,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part};
use oracles::space::{host_diagonal_space, host_rdm1_space, host_sigma_space};

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// A seeded H over n orbitals: `h_eff` symmetric and `eri` with the
/// 8-fold symmetry, entries of order one.
fn integrals(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let raw_h: Vec<f64> = (0..n * n).map(|_| uniform(&mut state)).collect();
    let h = (0..n * n)
        .map(|i| 0.5 * (raw_h[i] + raw_h[(i % n) * n + i / n]))
        .collect();
    let raw: Vec<f64> = (0..n.pow(4)).map(|_| uniform(&mut state)).collect();
    let at = |t: usize, u: usize, v: usize, w: usize| raw[((t * n + u) * n + v) * n + w];
    let mut eri = vec![0.0; n.pow(4)];
    for t in 0..n {
        for u in 0..n {
            for v in 0..n {
                for w in 0..n {
                    eri[((t * n + u) * n + v) * n + w] = (at(t, u, v, w)
                        + at(u, t, v, w)
                        + at(t, u, w, v)
                        + at(u, t, w, v)
                        + at(v, w, t, u)
                        + at(w, v, t, u)
                        + at(v, w, u, t)
                        + at(w, v, u, t))
                        / 8.0;
                }
            }
        }
    }
    (h, eri)
}

/// A block of `k` random unit vectors of `dim`.
fn unit_block(dim: usize, k: usize, state: &mut u64) -> Vec<f64> {
    let mut x: Vec<f64> = (0..dim * k).map(|_| uniform(state)).collect();
    for v in x.chunks_mut(dim) {
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        v.iter_mut().for_each(|a| *a /= norm);
    }
    x
}

/// `max |a − b|` over `max |b|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    off / top.max(f64::MIN_POSITIVE)
}

/// The ledger's budget on GPU 0, the library checked.
fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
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

/// A restricted space: its two sets, built at one more hole and electron
/// than its limits, and the space and its extended space over them.
struct Restricted {
    alpha: StringSet,
    beta: StringSet,
    space: Space,
    extended: Space,
}

impl Restricted {
    /// N_α and N_β in n orbitals, RAS1 and RAS3 of `n1` and `n3`, at most
    /// `holes` holes and `electrons` electrons.
    fn new(
        n: usize,
        (na, nb): (usize, usize),
        (n1, n3): (usize, usize),
        (holes, electrons): (usize, usize),
    ) -> Self {
        let set = |e| StringSet::restricted(n, e, n1, n3, holes + 1, electrons + 1).unwrap();
        let (alpha, beta) = (set(na), set(nb));
        let space = Space::new(&alpha, &beta, holes, electrons).unwrap();
        let extended = Space::new(&alpha, &beta, holes + 1, electrons + 1).unwrap();
        Restricted {
            alpha,
            beta,
            space,
            extended,
        }
    }

    /// The sets and the space, as the oracles take them.
    fn oracle(&self) -> (&StringSet, &StringSet, &Space) {
        (&self.alpha, &self.beta, &self.space)
    }
}

/// What one sigma gives, read back: σ of the block, diag(H), and each
/// column's 1-RDM.
struct Run {
    sigma: Vec<f64>,
    diagonal: Vec<f64>,
    rdm1: Vec<Vec<f64>>,
}

/// The device copy of `set` in `table`, with the tables of `spaces` when
/// it is their α set, synced.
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

/// One sigma over `alpha` and `beta`, restricted to `spaces` when given
/// and the plain CAS path when not, its integrals set, applied to `x` and
/// read back, in the full layout.
fn run(
    (budget, gpu): (&Budget<'_>, &GpuResources),
    (alpha, beta): (&StringSet, &StringSet),
    spaces: Option<(&Space, &Space)>,
    (e_core, h, eri): (f64, &[f64], &[f64]),
    x: &[f64],
) -> Run {
    let stream = gpu.stream();
    let one = alpha.n_electrons() == beta.n_electrons();
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let spans = match spaces {
        Some(spaces) => SigmaSpans::restricted(&mut at, alpha, beta, spaces).unwrap(),
        None => SigmaSpans::new(&mut at, alpha, beta).unwrap(),
    };
    let tables = ledger();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, spaces);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let mut sigma = spans.carve(&lease, 0);
    let staging = budget.pinned::<f64>(0, sigma.staging_len());
    drop(
        sigma
            .set_integrals(stream, e_core, h, eri, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let dim = sigma.dim(Layout::Full);
    let xd = device(budget, stream, x);
    let mut y = budget.device::<f64>(0, x.len());
    let mut scratch = budget.device::<f64>(0, sigma.scratch_len(Layout::Full));
    sigma
        .apply(gpu, &dev_a, dev_b, Layout::Full, &xd, &mut y, &mut scratch)
        .unwrap();
    let mut diagonal = budget.device::<f64>(0, dim);
    sigma.diagonal(gpu, &dev_a, dev_b, &mut diagonal).unwrap();
    let n = alpha.n_orbitals();
    let rdm1 = (0..x.len() / dim)
        .map(|j| {
            let c = part(&xd, j * dim, dim);
            let mut gamma = budget.device::<f64>(0, n * n);
            sigma
                .rdm1(
                    gpu,
                    &dev_a,
                    dev_b,
                    Layout::Full,
                    &c,
                    &mut gamma,
                    &mut scratch,
                )
                .unwrap();
            read(budget, stream, &gamma)
        })
        .collect();
    Run {
        sigma: read(budget, stream, &y),
        diagonal: read(budget, stream, &diagonal),
        rdm1,
    }
}

/// E_core, h_eff and (tu|vw) over the active orbitals.
type Integrals = (f64, Vec<f64>, Vec<f64>);

/// The `values` of an array of the fixtures.
fn values(v: &serde_json::Value) -> Vec<f64> {
    v["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// A JSON document of `tests/data/`.
fn fixture(name: &str) -> serde_json::Value {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A case of `ras_direct_spin1.json`, its space built from its spec, and
/// its integrals, `direct_spin1.json`'s case it names: E_core, h_eff and
/// (tu|vw).
fn ras_case(case: &serde_json::Value, spin1: &serde_json::Value) -> (Restricted, Integrals) {
    let int = |key: &str| case[key].as_u64().unwrap() as usize;
    let ras: Vec<usize> = (case["ras"].as_array().unwrap().iter())
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let restricted = Restricted::new(
        int("n_orbitals"),
        (int("n_alpha"), int("n_beta")),
        (ras[0], ras[2]),
        (int("max_holes"), int("max_electrons")),
    );
    let source = (spin1["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == case["integrals"])
        .unwrap();
    let integrals = (
        source["e_core"].as_f64().unwrap(),
        values(&source["h1"]),
        values(&source["eri"]),
    );
    (restricted, integrals)
}

/// Each restricted space against the oracles: σ of a block of two random
/// unit vectors of the space, diag(H) and each column's 1-RDM within 1e-12
/// of the largest element of the oracles', on the five spaces of
/// `ras_direct_spin1.json` over their own integrals (a singlet over three
/// subspaces, a doublet, a triplet, an empty RAS1, an empty RAS3) and on
/// random integrals over larger ones: CAS(8,8) at one hole and one
/// electron, (5, 3) in 9 orbitals at two of each, and 10 orbitals over
/// (5, 5) at two of each.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_restricted_space_matches_the_host_oracles() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (doc, spin1) = (
        fixture("ras_direct_spin1.json"),
        fixture("direct_spin1.json"),
    );
    let mut cases: Vec<(String, Restricted, Integrals)> = (doc["cases"].as_array().unwrap().iter())
        .map(|case| {
            let (space, integrals) = ras_case(case, &spin1);
            (case["name"].as_str().unwrap().to_owned(), space, integrals)
        })
        .collect();
    for (n, sector, subspaces, limits) in [
        (8, (4, 4), (2, 2), (1, 1)),
        (9, (5, 3), (3, 3), (2, 2)),
        (10, (5, 5), (3, 3), (2, 2)),
    ] {
        let (h, eri) = integrals(n, 4371 + n as u64);
        let name = format!("n {n}, {sector:?}, RAS1 and RAS3 {subspaces:?} at {limits:?}");
        cases.push((
            name,
            Restricted::new(n, sector, subspaces, limits),
            (-3.25, h, eri),
        ));
    }
    for (name, r, (e_core, h, eri)) in &cases {
        let dim = r.space.dimension();
        assert!(r.space.blocks().len() > 1, "{name}: a space of one block");
        let mut state = 17 + dim as u64;
        let x = unit_block(dim, 2, &mut state);
        let got = run(
            (&budget, &gpu),
            (&r.alpha, &r.beta),
            Some((&r.space, &r.extended)),
            (*e_core, h, eri),
            &x,
        );
        for (j, c) in x.chunks(dim).enumerate() {
            let want = host_sigma_space(r.oracle(), *e_core, h, eri, c);
            let err = relative(&got.sigma[j * dim..(j + 1) * dim], &want);
            assert!(err < 1e-12, "{name}, column {j}: sigma off by {err:e}");
            let err = relative(&got.rdm1[j], &host_rdm1_space(r.oracle(), c));
            assert!(err < 1e-12, "{name}, column {j}: rdm1 off by {err:e}");
        }
        let want = host_diagonal_space(r.oracle(), *e_core, h, eri);
        let err = relative(&got.diagonal, &want);
        assert!(err < 1e-12, "{name}: diagonal off by {err:e}");
    }
}

/// Against the masked `fci.direct_spin1`: on every case of
/// `ras_direct_spin1.json`, its determinants in block order are the
/// space's elements, and through them, at E_core 0, diag(H) within 1e-10
/// of `make_hdiag`'s and σ of each stored vector within 1e-10 of its
/// stored P H c, `contract_2e`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_matches_the_masked_fci() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (doc, spin1) = (
        fixture("ras_direct_spin1.json"),
        fixture("direct_spin1.json"),
    );
    let mut checked = 0;
    for case in doc["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (r, (_, h, eri)) = ras_case(case, &spin1);
        // (I_α, I_β, element of the full layout), by element of the space.
        let dets: Vec<[usize; 3]> = (case["determinants"].as_array().unwrap().iter())
            .map(|d| [0, 1, 2].map(|k| d[k].as_u64().unwrap() as usize))
            .collect();
        assert_eq!(dets.len(), r.space.dimension(), "{name}");
        for (at, &[a, b, _]) in dets.iter().enumerate() {
            assert_eq!(r.space.element(a, b), Some(at), "{name}: ({a}, {b})");
        }
        let gather = |full: &[f64]| dets.iter().map(|d| full[d[2]]).collect::<Vec<f64>>();
        let vectors: Vec<f64> = (case["vectors"].as_array().unwrap().iter())
            .flat_map(|v| gather(&values(v)))
            .collect();
        let got = run(
            (&budget, &gpu),
            (&r.alpha, &r.beta),
            Some((&r.space, &r.extended)),
            (0.0, &h, &eri),
            &vectors,
        );
        let off = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        let err = off(&got.diagonal, &gather(&values(&case["hdiag"])));
        assert!(err < 1e-10, "{name}: diagonal off by {err:e}");
        let dim = dets.len();
        for (j, sigma) in case["sigmas"].as_array().unwrap().iter().enumerate() {
            let err = off(&got.sigma[j * dim..(j + 1) * dim], &gather(&values(sigma)));
            assert!(err < 1e-10, "{name}, vector {j}: sigma off by {err:e}");
            checked += 1;
        }
    }
    assert!(checked >= 15, "every case's vectors: {checked}");
}

/// A space whose limits no determinant violates, over sets split into
/// several classes, against the CAS path: σ of a block of two random unit
/// vectors, diag(H) and the 1-RDMs within 1e-12 relative of the plain
/// `Sigma`'s over the unrestricted sets, each element taken through the
/// strings' bit patterns. Six orbitals over (3, 3) and over (3, 2), and
/// eight over (4, 4).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_space_no_limit_restricts_is_the_cas() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, (na, nb), (n1, n3)) in [
        (6, (3, 3), (2, 2)),
        (6, (3, 2), (2, 1)),
        (8, (4, 4), (3, 2)),
    ] {
        // At these limits every string, and every pair, is allowed.
        let r = Restricted::new(n, (na, nb), (n1, n3), (2 * n1, 2 * n3));
        let cas = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let dim = r.space.dimension();
        assert_eq!(dim, cas.0.count() * cas.1.count());
        assert!(r.space.blocks().len() > 1);
        // The CAS element of each of the space's.
        let mut map = vec![0; dim];
        for a in 0..r.alpha.count() {
            for b in 0..r.beta.count() {
                let ca = cas.0.address(r.alpha.strings()[a]).unwrap();
                let cb = cas.1.address(r.beta.strings()[b]).unwrap();
                map[r.space.element(a, b).unwrap()] = ca * cas.1.count() + cb;
            }
        }
        let (h, eri) = integrals(n, 5531 + n as u64 + na as u64);
        let e_core = 1.75;
        let mut state = 29 + dim as u64;
        let x = unit_block(dim, 2, &mut state);
        // The same vectors in the CAS's order.
        let mut x_cas = vec![0.0; x.len()];
        for (j, c) in x.chunks(dim).enumerate() {
            for (at, &v) in c.iter().enumerate() {
                x_cas[j * dim + map[at]] = v;
            }
        }
        let got = run(
            (&budget, &gpu),
            (&r.alpha, &r.beta),
            Some((&r.space, &r.extended)),
            (e_core, &h, &eri),
            &x,
        );
        let want = run(
            (&budget, &gpu),
            (&cas.0, &cas.1),
            None,
            (e_core, &h, &eri),
            &x_cas,
        );
        let back = |v: &[f64]| {
            v.chunks(dim)
                .flat_map(|c| map.iter().map(|&m| c[m]).collect::<Vec<f64>>())
                .collect::<Vec<f64>>()
        };
        let what = format!("n {n}, ({na}, {nb})");
        let err = relative(&got.sigma, &back(&want.sigma));
        assert!(err < 1e-12, "{what}: sigma off the CAS's by {err:e}");
        let err = relative(&got.diagonal, &back(&want.diagonal));
        assert!(err < 1e-12, "{what}: diagonal off the CAS's by {err:e}");
        for j in 0..2 {
            let err = relative(&got.rdm1[j], &want.rdm1[j]);
            assert!(
                err < 1e-12,
                "{what}, column {j}: rdm1 off the CAS's by {err:e}"
            );
        }
    }
}
