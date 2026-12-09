//! The CCSD Λ phase, `fb_cc::ccsd::lambda`, on GPU 0 (tier 4), against
//! the host's dense evaluation of `docs/ccsd_gradient.md`'s formulas,
//! those of `steps/tests/data/ccsd_gradient_dense.py`'s `equations`,
//! transcribed einsum by einsum over seeded dressed blocks, `t2`, `u`,
//! `λ1`, `λ2` and Fock blocks: Λ2's residual g2, the ladder phase's over
//! [`LambdaPhase::exchange`]'s copy of `B̃_vv` with `λ2` in `t2`'s place
//! and this phase's rows summed by [`ResidualPhase::omega`], at every
//! placement (the widest one-GPU run, blocks of one and two orbitals,
//! `B̃_vv` streamed, two logical GPUs of one card) against the host's and
//! against the widest run; the start `λ = t`; and a grant a byte under the
//! least refused.
//!
//! **The bar** is the issue's: `o v ε` times the product of each term's
//! operands' largest elements, summed over the page's terms of g2
//! ([`issue_bar`]), the intermediates' largest elements the host's. A
//! wrong sign, factor or index on any term moves an element by the term's
//! size, `1e-2` and more on these numbers, against a bar near `1e-13`.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::HashMap;

use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::LambdaPhase;
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream};
use fb_core_gpu::flow::fan_out;

/// `n_aux`, `n_act`, `n_vir`: three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals, so a virtual block of two
/// does too.
const DIMS: (usize, usize, usize) = (10, 3, 5);

/// Uniform in [-1, 1): splitmix64, so each tensor's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `n` seeded numbers in [-1, 1), times `scale`.
fn seeded(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut state = seed;
    (0..n).map(|_| scale * uniform(&mut state)).collect()
}

/// A tensor on the host: its elements row-major and its extents.
type Tensor = (Vec<f64>, Vec<usize>);

/// numpy's einsum over two or three operands, by brute force: every
/// assignment of the spec's letters, each product added into the
/// output's element. `ops` are the operands' elements and extents in the
/// spec's order.
fn einsum(spec: &str, ops: &[(&[f64], &[usize])]) -> Tensor {
    let (ins, out) = spec.split_once("->").unwrap();
    let terms: Vec<&str> = ins.split(',').collect();
    assert_eq!(terms.len(), ops.len(), "{spec}");
    let mut extent: HashMap<char, usize> = HashMap::new();
    for (term, (data, dims)) in terms.iter().zip(ops) {
        assert_eq!(term.len(), dims.len(), "{spec}");
        assert_eq!(data.len(), dims.iter().product::<usize>(), "{spec}");
        for (c, &d) in term.chars().zip(dims.iter()) {
            assert_eq!(*extent.entry(c).or_insert(d), d, "{spec}: {c}");
        }
    }
    let letters: Vec<char> = extent.keys().copied().collect();
    let dims: Vec<usize> = letters.iter().map(|c| extent[c]).collect();
    let out_dims: Vec<usize> = out.chars().map(|c| extent[&c]).collect();
    let mut result = vec![0.0; out_dims.iter().product()];
    // The flat offset of `term` at the assignment `at`.
    let offset = |term: &str, shape: &[usize], at: &[usize]| {
        term.chars().zip(shape).fold(0, |n, (c, &d)| {
            let k = letters.iter().position(|&x| x == c).unwrap();
            n * d + at[k]
        })
    };
    let mut at = vec![0; letters.len()];
    'all: loop {
        let product: f64 = (terms.iter().zip(ops))
            .map(|(term, (data, shape))| data[offset(term, shape, &at)])
            .product();
        result[offset(out, &out_dims, &at)] += product;
        for k in (0..at.len()).rev() {
            at[k] += 1;
            if at[k] < dims[k] {
                continue 'all;
            }
            at[k] = 0;
        }
        break;
    }
    (result, out_dims)
}

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(o: usize, v: usize, i: usize, j: usize, a: usize, b: usize) -> usize {
    b + v * (a + v * (j + o * i))
}

/// An amplitude-shaped tensor with `x_ij^ab = x_ji^ba`, from `seed`.
fn paired(seed: u64) -> Vec<f64> {
    let (_, o, v) = DIMS;
    let s = seeded(o * o * v * v, seed, 1.0);
    let mut x = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    x[at(o, v, i, j, a, b)] =
                        0.25 * (s[at(o, v, i, j, a, b)] + s[at(o, v, j, i, b, a)]);
                }
            }
        }
    }
    x
}

/// The phase's operands on the host, in `docs/ccsd.md`'s layouts.
struct Inputs {
    t1: Vec<f64>,
    t2: Vec<f64>,
    u: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    g: Vec<f64>,
    oo: Vec<f64>,
    ov: Vec<f64>,
    vo: Vec<f64>,
    vv: Vec<f64>,
    f_ov: Vec<f64>,
    fp_oo: Vec<f64>,
    fp_vv: Vec<f64>,
}

/// Seeded dressed blocks and Fock blocks, `t1` and `λ1`, and `t2` and
/// `λ2` with the pair symmetry; `u` and `(ia|jb)` from them by the page's
/// formulas.
fn inputs() -> Inputs {
    let (q, o, v) = DIMS;
    let t2 = paired(5);
    let mut u = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    u[at(o, v, i, j, a, b)] =
                        2.0 * t2[at(o, v, i, j, a, b)] - t2[at(o, v, i, j, b, a)];
                }
            }
        }
    }
    let ov = seeded(o * v * q, 11, 1.0);
    // (ia|jb) at [i, j, a, b], B_ov as [i, a, Q].
    let (g, _) = einsum("iaQ,jbQ->ijab", &[(&ov, &[o, v, q]), (&ov, &[o, v, q])]);
    Inputs {
        t1: seeded(o * v, 3, 0.1),
        t2,
        u,
        l1: seeded(o * v, 7, 0.5),
        l2: paired(9),
        g,
        oo: seeded(o * o * q, 13, 1.0),
        ov,
        vo: seeded(o * v * q, 17, 1.0),
        vv: seeded(v * v * q, 19, 1.0),
        f_ov: seeded(o * v, 23, 1.0),
        fp_oo: seeded(o * o, 31, 1.0),
        fp_vv: seeded(v * v, 37, 1.0),
    }
}

/// The host's g2, `o × o × v × v`, and the largest element of every
/// operand of its terms, by name: `equations` of
/// `ccsd_gradient_dense.py`, einsum by einsum, over the slabs in their
/// device layouts (`B̃_Q,ki` as `[i, k, Q]`, `B_Q,ia` and `B̃_Q,ai` as
/// `[i, a, Q]`, `B̃_Q,ac` as `[a, c, Q]`, `(ia|jb)` as `[i, j, a, b]`).
#[allow(
    clippy::too_many_lines,
    reason = "every einsum of the script, in order"
)]
fn host(x: &Inputs) -> (Vec<f64>, HashMap<&'static str, f64>) {
    let (q, o, v) = DIMS;
    let t4 = [o, o, v, v];
    let (oo_d, ov_d, vv_d) = ([o, o, q], [o, v, q], [v, v, q]);
    let e = |spec: &str, ops: &[(&[f64], &[usize])]| einsum(spec, ops).0;
    let lb: Vec<f64> = x.l2.iter().map(|y| 2.0 * y).collect();
    // ovov[i, a, j, b] = (ia|jb), and L = 2 ovov − ovov.transpose(0, 3, 2, 1).
    let ovov = e("ijab->iajb", &[(&x.g, &t4)]);
    let ovov4 = [o, v, o, v];
    let swap = e("ldkc->lckd", &[(&ovov, &ovov4)]);
    let lov: Vec<f64> = ovov.iter().zip(&swap).map(|(a, b)| 2.0 * a - b).collect();
    // F′, as the page writes it: given.
    let (gvv, goo) = (&x.fp_vv, &x.fp_oo);
    let inner1 = {
        let a = e("ikQ,acQ->kiac", &[(&x.oo, &oo_d), (&x.vv, &vv_d)]);
        let b = e("liad,kdlc->kiac", &[(&x.t2, &t4), (&ovov, &ovov4)]);
        a.iter()
            .zip(&b)
            .map(|(a, b)| a - 0.5 * b)
            .collect::<Vec<_>>()
    };
    let inner2 = {
        let a = e("iaQ,kcQ->aikc", &[(&x.vo, &ov_d), (&x.ov, &ov_d)]);
        let b = e("acQ,ikQ->aikc", &[(&x.vv, &vv_d), (&x.oo, &oo_d)]);
        let c = e("ilad,ldkc->aikc", &[(&x.u, &t4), (&lov, &ovov4)]);
        (a.iter().zip(&b).zip(&c))
            .map(|((a, b), c)| 2.0 * a - b + 0.5 * c)
            .collect::<Vec<_>>()
    };
    let wkl = {
        let a = e("ikQ,jlQ->klij", &[(&x.oo, &oo_d), (&x.oo, &oo_d)]);
        let b = e("ijcd,kcld->klij", &[(&x.t2, &t4), (&ovov, &ovov4)]);
        a.iter().zip(&b).map(|(a, b)| a + b).collect::<Vec<_>>()
    };
    // The adjoint weights.
    let phi_vv = e("ijab,ijac->bc", &[(&lb, &t4), (&x.t2, &t4)]);
    let phi_oo: Vec<f64> = (e("ijab,ikab->kj", &[(&lb, &t4), (&x.t2, &t4)]).iter())
        .map(|y| -y)
        .collect();
    let i1 = {
        let a = e("ijab,kjbc->kiac", &[(&lb, &t4), (&x.t2, &t4)]);
        let b = e("ijba,kjbc->kiac", &[(&lb, &t4), (&x.t2, &t4)]);
        a.iter()
            .zip(&b)
            .map(|(a, b)| -0.5 * a - b)
            .collect::<Vec<_>>()
    };
    let i2: Vec<f64> = (e("ijab,jkbc->aikc", &[(&lb, &t4), (&x.u, &t4)]).iter())
        .map(|y| 0.5 * y)
        .collect();
    let wh = e("ijab,klab->klij", &[(&x.l2, &t4), (&x.t2, &t4)]);
    let (o4, voov) = ([o, o, o, o], [v, o, o, v]);
    // Λ2: T (direct) and U (through u).
    let tt_terms: [(f64, Vec<f64>); 8] = [
        (
            1.0,
            e(
                "ijab,acQ,bdQ->ijcd",
                &[(&x.l2, &t4), (&x.vv, &vv_d), (&x.vv, &vv_d)],
            ),
        ),
        (1.0, e("ijab,klij->klab", &[(&x.l2, &t4), (&wkl, &o4)])),
        (1.0, e("klij,kcld->ijcd", &[(&wh, &o4), (&ovov, &ovov4)])),
        (-0.5, e("ijab,kiac->kjbc", &[(&lb, &t4), (&inner1, &t4)])),
        (-1.0, e("ijab,kibc->kjac", &[(&lb, &t4), (&inner1, &t4)])),
        (-0.5, e("kiac,kdlc->liad", &[(&i1, &t4), (&ovov, &ovov4)])),
        (1.0, e("ijab,bc->ijac", &[(&lb, &t4), (gvv, &[v, v])])),
        (-1.0, e("ijab,kj->ikab", &[(&lb, &t4), (goo, &[o, o])])),
    ];
    let yp = e("ia,adQ->idQ", &[(&x.l1, &[o, v]), (&x.vv, &vv_d)]);
    let vp = e("ikQ,ia->kaQ", &[(&x.oo, &oo_d), (&x.l1, &[o, v])]);
    let uu_terms: [(f64, Vec<f64>); 8] = [
        (1.0, e("iajb->ijab", &[(&ovov, &ovov4)])),
        (1.0, e("kcQ,idQ->kicd", &[(&x.ov, &ov_d), (&yp, &ov_d)])),
        (-1.0, e("kaQ,lcQ->klac", &[(&vp, &ov_d), (&x.ov, &ov_d)])),
        (
            1.0,
            e("ia,kc->ikac", &[(&x.l1, &[o, v]), (&x.f_ov, &[o, v])]),
        ),
        (0.5, e("ijab,aikc->jkbc", &[(&lb, &t4), (&inner2, &voov)])),
        (0.5, e("aikc,ldkc->ilad", &[(&i2, &voov), (&lov, &ovov4)])),
        (
            -1.0,
            e("bc,ldkc->klbd", &[(&phi_vv, &[v, v]), (&ovov, &ovov4)]),
        ),
        (
            1.0,
            e("kj,kdlc->ljcd", &[(&phi_oo, &[o, o]), (&ovov, &ovov4)]),
        ),
    ];
    let sum = |terms: &[(f64, Vec<f64>)]| {
        let mut out = vec![0.0; o * o * v * v];
        for (c, term) in terms {
            out.iter_mut().zip(term).for_each(|(y, t)| *y += c * t);
        }
        out
    };
    let (tt, uu) = (sum(&tt_terms), sum(&uu_terms));
    let mut raw = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let y = at(o, v, i, j, a, b);
                    raw[y] = tt[y] + 2.0 * uu[y] - uu[at(o, v, i, j, b, a)];
                }
            }
        }
    }
    let mut g2 = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let y = at(o, v, i, j, a, b);
                    g2[y] = 0.5 * (raw[y] + raw[at(o, v, j, i, b, a)]);
                }
            }
        }
    }
    let max = |t: &[f64]| t.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    let largest = HashMap::from([
        ("l1", max(&x.l1)),
        ("l2", max(&x.l2)),
        ("lb", max(&lb)),
        ("g", max(&x.g)),
        ("lov", max(&lov)),
        ("ov", max(&x.ov)),
        ("vv", max(&x.vv)),
        ("f_ov", max(&x.f_ov)),
        ("fp_oo", max(goo)),
        ("fp_vv", max(gvv)),
        ("X", max(&inner1)),
        ("Y", max(&inner2)),
        ("W", max(&wkl)),
        ("Xb", max(&i1)),
        ("Yb", max(&i2)),
        ("Wb", max(&wh)),
        ("Zb", max(&yp)),
        ("Vb", max(&vp)),
        ("Fvv", max(&phi_vv)),
        ("Foo", max(&phi_oo)),
    ]);
    (g2, largest)
}

/// The issue's bar on g2: `o v ε` times the product of each term's
/// operands' largest elements and its coefficient's magnitude, summed over
/// the page's terms; a term of ū counts three times, its weight in
/// `2 ū − ūᵀ`.
fn issue_bar(m: &HashMap<&'static str, f64>) -> f64 {
    let (_, o, v) = DIMS;
    let tbar = m["l2"] * m["vv"] * m["vv"]
        + m["l2"] * m["W"]
        + m["Wb"] * m["g"]
        + 0.5 * m["lb"] * m["X"]
        + m["lb"] * m["X"]
        + 0.5 * m["Xb"] * m["g"]
        + m["lb"] * m["fp_vv"]
        + m["lb"] * m["fp_oo"];
    let ubar = m["g"]
        + m["ov"] * m["Zb"]
        + m["Vb"] * m["ov"]
        + m["l1"] * m["f_ov"]
        + 0.5 * m["lb"] * m["Y"]
        + 0.5 * m["Yb"] * m["lov"]
        + m["Fvv"] * m["g"]
        + m["Foo"] * m["g"];
    (o * v) as f64 * f64::EPSILON * (tbar + 3.0 * ubar)
}

/// `values` on logical GPU `k`, through `stream`, synced.
fn upload(budget: &Budget<'_>, k: usize, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(k, values.len());
    let mut staged = budget.pinned::<f64>(k, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// `buf` on logical GPU `k`, synced.
fn download(budget: &Budget<'_>, k: usize, stream: &Stream, buf: &DeviceBuf<f64>) -> Vec<f64> {
    let out = budget.pinned::<f64>(k, buf.len());
    stream.download(out, buf).unwrap().sync().unwrap().to_vec()
}

/// One logical GPU's copy of the resident operands.
struct Resident {
    t2: DeviceBuf<f64>,
    u: DeviceBuf<f64>,
    l1: DeviceBuf<f64>,
    l2: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    oo: DeviceBuf<f64>,
    ov: DeviceBuf<f64>,
    vo: DeviceBuf<f64>,
    f_ov: DeviceBuf<f64>,
    fp_oo: DeviceBuf<f64>,
    fp_vv: DeviceBuf<f64>,
}

impl Resident {
    fn new(budget: &Budget<'_>, k: usize, stream: &Stream, x: &Inputs) -> Resident {
        let up = |values: &[f64]| upload(budget, k, stream, values);
        Resident {
            t2: up(&x.t2),
            u: up(&x.u),
            l1: up(&x.l1),
            l2: up(&x.l2),
            g: up(&x.g),
            oo: up(&x.oo),
            ov: up(&x.ov),
            vo: up(&x.vo),
            f_ov: up(&x.f_ov),
            fp_oo: up(&x.fp_oo),
            fp_vv: up(&x.fp_vv),
        }
    }
}

/// The guards of `n` logical GPUs of card 0 and their ledger.
fn cards(n: usize) -> (Ledger, Vec<std::sync::Mutex<GpuResources>>) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    let devices = vec![0; n];
    let caps = Caps::read(&devices, &vec![None; n], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    (ledger, (0..n).map(|k| GpuResources::new(k, 0)).collect())
}

/// Every element of `got` within `bar` of `expected`; the largest error
/// printed beside the bar.
fn assert_within(what: &str, got: &[f64], expected: &[f64], bar: f64) {
    let mut largest = 0.0f64;
    for (at, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= bar,
            "{what}: element {at} is {g}, against {e}, past the bar {bar:.1e}"
        );
        largest = largest.max((g - e).abs());
    }
    println!("{what}: the largest error {largest:.1e}, the bar {bar:.1e}");
}

/// Λ2's residual g2 at every placement against the host's dense
/// evaluation and against the widest one-GPU run, within the issue's bar:
/// the ladder phase over [`LambdaPhase::exchange`]'s copy with `λ2` in
/// `t2`'s place, once, and this phase's rows at the widest run (one task,
/// `B̃_vv` resident), blocks of two orbitals (a ragged last one), blocks
/// of one, `B̃_vv` streamed a virtual row and two at a time, and the
/// widest and the narrowest dealt over two logical GPUs of one card, each
/// GPU's share on its own thread, summed by [`ResidualPhase::omega`].
///
/// Every scratch and result starts as NaN bytes, so a task that read what
/// it did not write, a row a share did not write, or a row taken from the
/// wrong GPU's result fails. Then the start, `λ = t`, bit for bit.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "one run over every placement")]
fn every_placements_lambda_residual_matches_the_hosts_dense_terms() {
    let (q, o, v) = DIMS;
    let x = inputs();
    let (g2_ref, largest) = host(&x);
    let bar = issue_bar(&largest);
    let biggest = g2_ref.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    assert!(biggest > 1.0, "g2 is not trivial: {biggest}");

    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let resident: Vec<_> = (held.iter().enumerate())
        .map(|(k, h)| Resident::new(&budget, k, h.stream(), &x))
        .collect();
    let rings = [ForkStream::new(0), ForkStream::new(0)];

    // The ladder's term over the exchanged copy, λ2 in t2's place, on GPU 0.
    let widest = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
    assert!(widest.resident() && widest.width() == o);
    let mut exchanged = vec![f64::NAN; x.vv.len()];
    widest.exchange(&x.vv, &mut exchanged);
    let ladder = {
        let phase = LadderPhase::new(q, o, v, usize::MAX).unwrap();
        let h = &*held[0];
        let mut slices = vec![f64::NAN; phase.slices_len()];
        let mut dealt = phase.deal(1, &mut slices);
        let mut scratch = budget.device::<f64>(0, phase.device_len());
        h.stream().fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let landing = budget.pinned::<f64>(0, phase.landing_len());
        let buffers = phase
            .run_share(
                (0, 1),
                h,
                &rings[0],
                staging,
                landing,
                &exchanged,
                &resident[0].l2,
                &mut scratch,
                &mut dealt[0],
            )
            .unwrap();
        drop(buffers);
        drop(dealt);
        let mut ladder = vec![f64::NAN; o * o * v * v];
        phase.gather(&slices, &mut ladder);
        ladder
    };
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();

    // g2 from `phase` dealt over the first `n` GPUs.
    let mut dealt = |phase: LambdaPhase, n: usize| {
        let work: Vec<_> = (held.iter_mut().zip(&resident).zip(&rings))
            .take(n)
            .enumerate()
            .map(|(k, ((h, r), ring))| {
                let h = &mut **h;
                let mut scratch = budget.device::<f64>(k, phase.device_len());
                let mut out = budget.device::<f64>(k, phase.out_len());
                h.stream().fill(&mut scratch, 0xFF).unwrap();
                h.stream().fill(&mut out, 0xFF).unwrap();
                let staging = budget.pinned::<f64>(k, phase.staging_len());
                let down = budget.pinned::<f64>(k, phase.out_len());
                (k, h, r, ring, scratch, out, staging, down)
            })
            .collect();
        let vv = &x.vv;
        let shares = fan_out(
            work,
            |(k, h, r, ring, mut scratch, mut out, staging, down)| {
                let staging = phase.run_share(
                    (k, n),
                    h,
                    ring,
                    staging,
                    vv,
                    (&r.t2, &r.u),
                    (&r.l1, &r.l2),
                    (&r.g, &r.oo, &r.ov, &r.vo),
                    (&r.f_ov, &r.fp_oo, &r.fp_vv),
                    &mut scratch,
                    &mut out,
                )?;
                drop(staging);
                let got = h.stream().download(down, &out)?.sync()?;
                Ok(got.to_vec())
            },
        )
        .unwrap();
        // Λ1's part is not this phase's: zero, so Ω's copy of it is.
        let mut gathered = vec![0.0; phase.out_len()];
        phase.gather(&shares, &mut gathered);
        let mut g2 = vec![f64::NAN; phase.out_len()];
        residual.omega(&ladder, &gathered, &mut g2);
        g2.truncate(o * o * v * v);
        g2
    };

    let one = dealt(widest, 1);
    assert_within("widest: g2", &one, &g2_ref, bar);

    let resident_bytes = 8 * LambdaPhase::resident_len(o, v);
    let cut = |w, nv| {
        LambdaPhase::new(q, o, v, resident_bytes + LambdaPhase::bytes(q, o, v, w, nv)).unwrap()
    };
    let placements = [
        (cut(2, v), 1, (2, v)),
        (cut(1, v), 1, (1, v)),
        (cut(1, 1), 1, (1, 1)),
        (cut(1, 2), 1, (1, 2)),
        (widest, 2, (o, v)),
        (cut(1, 1), 2, (1, 1)),
    ];
    for (phase, n, (w, nv)) in placements {
        assert_eq!(
            (phase.width(), phase.vir_width()),
            (w, nv),
            "the grant's cut"
        );
        let what = format!("width {w}, {nv} virtual rows, {n} GPU(s)");
        let g2 = dealt(phase, n);
        assert_within(&format!("{what}: g2"), &g2, &g2_ref, bar);
        assert_within(&format!("{what}: g2, widest"), &g2, &one, bar);
    }

    // The start: λ = t.
    let h = &*held[0];
    let (t1, t2) = (
        upload(&budget, 0, h.stream(), &x.t1),
        upload(&budget, 0, h.stream(), &x.t2),
    );
    let (mut l1, mut l2) = (
        budget.device::<f64>(0, o * v),
        budget.device::<f64>(0, o * o * v * v),
    );
    h.stream().fill(&mut l1, 0xFF).unwrap();
    h.stream().fill(&mut l2, 0xFF).unwrap();
    widest.start(h, &t1, &t2, &mut l1, &mut l2).unwrap();
    let bits = |y: &[f64]| y.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&download(&budget, 0, h.stream(), &l1)), bits(&x.t1));
    assert_eq!(bits(&download(&budget, 0, h.stream(), &l2)), bits(&x.t2));
}

/// A grant a byte under the least, `λ1` and `λ2` with
/// [`LambdaPhase::bytes`] at widths of one, refused as `InvalidConfig`
/// naming the least's bytes, the grant's and `λ2`'s; the least itself
/// accepted at those widths.
#[test]
fn a_grant_a_byte_under_the_least_is_refused() {
    let (q, o, v) = DIMS;
    let least = 8 * LambdaPhase::resident_len(o, v) + LambdaPhase::bytes(q, o, v, 1, 1);
    let phase = LambdaPhase::new(q, o, v, least).unwrap();
    assert_eq!((phase.width(), phase.vir_width()), (1, 1));
    let refused = LambdaPhase::new(q, o, v, least - 1).unwrap_err();
    assert_eq!(refused.kind, ErrorKind::InvalidConfig);
    let message = refused.to_string();
    let l2 = 8 * o * o * v * v;
    for named in [least.to_string(), (least - 1).to_string(), l2.to_string()] {
        assert!(message.contains(&named), "{message}");
    }
}
