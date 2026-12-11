//! The CCSD Λ phase, `fb_cc::ccsd::lambda`, on GPU 0 (tier 4), against
//! the host's dense evaluation of `docs/ccsd_gradient.md`'s formulas,
//! those of `steps/tests/data/ccsd_gradient_dense.py`'s `equations`,
//! transcribed einsum by einsum over seeded dressed blocks, `t2`, `u`,
//! `λ1`, `λ2` and Fock blocks: Λ2's residual g2, the ladder phase's over
//! [`LambdaPhase::exchange`]'s copy of `B̃_vv` with `λ2` in `t2`'s place
//! and this phase's rows summed by [`ResidualPhase::omega`], at every
//! placement (the widest one-GPU run, blocks of one and two orbitals,
//! `B̃_vv` streamed, two logical GPUs of one card) against the host's and
//! against the widest run; the start `λ = t`; g formed on gpu0, the other
//! GPU's rows placed there ([`LambdaPhase::gather_rest`]), g1 beside them
//! and the permute-add's sum, against the host's gather and sum, exactly;
//! the homogeneous phases, the left sigma's, `g(λ) − g(0)` and zero at
//! `λ = 0`; and a grant a byte under the least refused.
//!
//! And the Λ iteration itself, `fb_cc::ccsd::lambda::iterate`, on the
//! frozen-core water's committed MO store, core Hamiltonian and orbitals
//! (`tests/common`'s `ccsd_store` and `ccsd_core`) at the CCSD
//! iteration's amplitudes (`common::ccsd`), its λ's norms against PySCF's
//! `solve_lambda` over the same fit, `tests/data/ccsd_gradient.json`
//! (`ccsd_gradient_reference.py`): moved from `fb-steps`'
//! `tests/device/ccsd_lambda_device.rs` (#3677) under its name there, at
//! its bar, 1e-8 on each norm, the two solves' stopping points, 1e-9 each
//! in the update's largest element, times ten. λ is mapped to PySCF's
//! normalisation by `docs/ccsd_gradient.md`'s "The decisions", `l1 = ½
//! λ1` and `l2 = (2 λ2 + λ2ᵀ) / 3`, `ᵀ` exchanging a and b.
//!
//! **The bar** of the dense cases is the issue's: `o v ε` times the product of each term's
//! operands' largest elements, summed over the page's terms of g2
//! ([`issue_bar`]), the intermediates' largest elements the host's. A
//! wrong sign, factor or index on any term moves an element by the term's
//! size, `1e-2` and more on these numbers, against a bar near `1e-13`.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod common;

use std::collections::HashMap;

use fb_cc::ccsd::Vv;
use fb_cc::ccsd::iteration::Cut;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::{self, LambdaPhase};
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream, part_mut};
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
#[derive(Clone)]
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
    fb_recipes::check_library().unwrap();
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
                Vv::Host(&exchanged),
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

/// g formed on gpu0 is the host's, bit for bit, on one GPU and dealt over
/// two logical GPUs of one card, at the widest blocks and at blocks of
/// one orbital and one virtual row: gpu0's rows kept in its result, every
/// other GPU's down, up to gpu0 and copied in by task
/// ([`LambdaPhase::gather_rest`]), g1 up into the Λ1 part, and
/// `g2 = t̄^lad + Ŝ^Λ + P Ŝ^Λ` added there ([`ResidualPhase::sum`]),
/// against every GPU's rows down, the host's [`LambdaPhase::gather`], g1
/// written into the Λ1 part and [`ResidualPhase::omega`] over the same
/// seeded `t̄^lad`. The rows are one run's either way, the placing
/// copies, and the sum's two adds an element are the host's in its order,
/// each exact to its rounding. The rows gpu0 is given up are NaN where
/// its own tasks' are, and g's singles NaN on entry, so a row taken from
/// the wrong GPU, one not written or a g1 not placed shows.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn g_formed_on_gpu0_is_the_hosts_exactly() {
    let (q, o, v) = DIMS;
    let (len2, ov) = (o * o * v * v, o * v);
    let x = inputs();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let resident: Vec<_> = (held.iter().enumerate())
        .map(|(k, h)| Resident::new(&budget, k, h.stream(), &x))
        .collect();
    let ladder = seeded(len2, 53, 1.0);
    let g1 = seeded(ov, 59, 1.0);
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let widest = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
    let resident_bytes = 8 * LambdaPhase::resident_len(o, v);
    let narrowest =
        LambdaPhase::new(q, o, v, resident_bytes + LambdaPhase::bytes(q, o, v, 1, 1)).unwrap();
    assert_eq!((narrowest.width(), narrowest.vir_width()), (1, 1));
    for (phase, n) in [(widest, 1), (widest, 2), (narrowest, 1), (narrowest, 2)] {
        let what = format!("width {}, {n} GPU(s)", phase.width());
        // Each GPU's result on its device and read back.
        let mut outs = Vec::new();
        for (k, (h, r)) in held.iter().zip(&resident).take(n).enumerate() {
            let h = &**h;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            let mut out = budget.device::<f64>(k, phase.out_len());
            h.stream().fill(&mut scratch, 0xFF).unwrap();
            h.stream().fill(&mut out, 0xFF).unwrap();
            let staging = budget.pinned::<f64>(k, phase.staging_len().max(1));
            let staging = phase
                .run_share(
                    (k, n),
                    h,
                    &ForkStream::new(0),
                    staging,
                    &x.vv,
                    (&r.t2, &r.u),
                    (&r.l1, &r.l2),
                    (&r.g, &r.oo, &r.ov, &r.vo),
                    (&r.f_ov, &r.fp_oo, &r.fp_vv),
                    &mut scratch,
                    &mut out,
                )
                .unwrap();
            drop(staging);
            let read = download(&budget, k, h.stream(), &out);
            outs.push((out, read));
        }
        let shares: Vec<&[f64]> = outs.iter().map(|(_, read)| &read[..]).collect();
        let mut gathered = vec![f64::NAN; phase.out_len()];
        phase.gather(&shares, &mut gathered);
        gathered[len2..].copy_from_slice(&g1);
        let mut want = vec![f64::NAN; residual.out_len()];
        residual.omega(&ladder, &gathered, &mut want);

        let gpu0 = &*held[0];
        let nan = vec![f64::NAN; phase.out_len()];
        let mut shares = shares;
        shares[0] = &nan;
        let mut rest = vec![f64::NAN; phase.out_len()];
        phase.gather(&shares, &mut rest);
        let rest = upload(&budget, 0, gpu0.stream(), &rest);
        let out0 = &mut outs[0].0;
        phase.gather_rest(gpu0, n, &rest, out0).unwrap();
        let g1_up = upload(&budget, 0, gpu0.stream(), &g1);
        (gpu0.stream())
            .copy_device(&mut part_mut(out0, len2, ov), &g1_up)
            .unwrap();
        let mut start = ladder.clone();
        start.resize(residual.out_len(), f64::NAN);
        let mut g = upload(&budget, 0, gpu0.stream(), &start);
        residual.sum(gpu0, &*out0, &mut g).unwrap();
        let got = download(&budget, 0, gpu0.stream(), &g);
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits() && g.is_finite(),
                "{what}: element {at} is {g} on gpu0, {w} on the host"
            );
        }
    }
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

/// Λ1's `n_aux`, frozen, active and virtual counts: a frozen orbital, so
/// the commutator's frozen rows and columns are in it.
const DIMS1: (usize, usize, usize, usize) = (10, 1, 3, 5);

/// Λ1's operands on the host: a seeded B over every orbital, symmetric in
/// its two, `[Q, p, q]`; h, symmetric; `t1` and `λ1`; `t2` and `λ2` with
/// the pair symmetry.
#[derive(Clone)]
struct Inputs1 {
    b: Vec<f64>,
    h: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
}

fn inputs1() -> Inputs1 {
    let (q, f, o, v) = DIMS1;
    let n = f + o + v;
    let sym = |x: Vec<f64>, k: usize| {
        let mut out = x.clone();
        for r in 0..k {
            for p in 0..n {
                for s in 0..n {
                    out[(r * n + p) * n + s] =
                        0.5 * (x[(r * n + p) * n + s] + x[(r * n + s) * n + p]);
                }
            }
        }
        out
    };
    Inputs1 {
        b: sym(seeded(q * n * n, 61, 1.0), q),
        h: sym(seeded(n * n, 67, 1.0), 1),
        t1: seeded(o * v, 71, 0.1),
        t2: paired(73),
        l1: seeded(o * v, 79, 0.5),
        l2: paired(83),
    }
}

/// The host's g1, `o × v`, and the largest elements of the commutator's
/// operands, 𝒯(h), D̃, B̃ and Γ̃3: `equations` of
/// `ccsd_gradient_dense.py`, einsum by einsum, Γ̃3 every block but the
/// active-virtual one, which the commutator's virtual-occupied element
/// does not read.
#[allow(
    clippy::too_many_lines,
    reason = "every einsum of the script, in order"
)]
fn host1(x: &Inputs1) -> (Vec<f64>, [f64; 4]) {
    let (q, f, o, v) = DIMS1;
    let (no, n) = (f + o, f + o + v);
    let e = |spec: &str, ops: &[(&[f64], &[usize])]| einsum(spec, ops).0;
    let t4 = [o, o, v, v];
    let (nn, qnn) = ([n, n], [q, n, n]);
    let mut x_m = vec![0.0; n * n];
    let mut y_m = vec![0.0; n * n];
    for p in 0..n {
        x_m[p * n + p] = 1.0;
        y_m[p * n + p] = 1.0;
    }
    for i in 0..o {
        for a in 0..v {
            x_m[(no + a) * n + f + i] = -x.t1[a + v * i];
            y_m[(no + a) * n + f + i] = x.t1[a + v * i];
        }
    }
    let bh = e("pr,Qrs,sq->Qpq", &[(&x_m, &nn), (&x.b, &qnn), (&y_m, &nn)]);
    let hh = e("pr,rs,sq->pq", &[(&x_m, &nn), (&x.h, &nn), (&y_m, &nn)]);
    let blk = |t: &[f64], r: (usize, usize), c: (usize, usize)| {
        let mut out = Vec::with_capacity(q * r.1 * c.1);
        for qq in 0..q {
            for p in r.0..r.0 + r.1 {
                for s in c.0..c.0 + c.1 {
                    out.push(t[(qq * n + p) * n + s]);
                }
            }
        }
        out
    };
    let (occ, act, vir) = ((0, no), (f, o), (no, v));
    let dh: Vec<f64> = (0..q)
        .map(|qq| (0..no).map(|k| bh[(qq * n + k) * n + k]).sum())
        .collect();
    let (bov, boo, bvv) = (blk(&bh, act, vir), blk(&bh, act, act), blk(&bh, vir, vir));
    let (qov, qoo, qvv) = ([q, o, v], [q, o, o], [q, v, v]);
    let bvo = blk(&bh, vir, act);
    let qvo = [q, v, o];
    let u: Vec<f64> = (0..o * o * v * v)
        .map(|y| {
            let (ij, a, b) = (y / (v * v), y / v % v, y % v);
            2.0 * x.t2[y] - x.t2[(ij * v + b) * v + a]
        })
        .collect();
    let lb: Vec<f64> = x.l2.iter().map(|y| 2.0 * y).collect();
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
    let i2: Vec<f64> = (e("ijab,jkbc->aikc", &[(&lb, &t4), (&u, &t4)]).iter())
        .map(|y| 0.5 * y)
        .collect();
    let wh = e("ijab,klab->klij", &[(&x.l2, &t4), (&x.t2, &t4)]);
    let (o4, voov) = ([o, o, o, o], [v, o, o, v]);
    // Φ = ∂L/∂F̂ and D̂.
    let mut phi = vec![0.0; n * n];
    let phi_ov = e("ia,ikac->kc", &[(&x.l1, &[o, v]), (&u, &t4)]);
    for i in 0..o {
        for a in 0..v {
            phi[(no + a) * n + f + i] = x.l1[a + v * i];
            phi[(f + i) * n + no + a] = phi_ov[a + v * i];
        }
        for j in 0..o {
            phi[(f + i) * n + f + j] = phi_oo[j + o * i];
        }
    }
    for a in 0..v {
        for c in 0..v {
            phi[(no + a) * n + no + c] = phi_vv[c + v * a];
        }
    }
    let mut dhat = phi.clone();
    for k in 0..no {
        dhat[k * n + k] += 2.0;
    }
    // Γ̂3 by blocks.
    let mut g = vec![0.0; q * n * n];
    let ph: Vec<f64> = e("pq,Qpq->Q", &[(&phi, &nn), (&bh, &qnn)]);
    let pk = e(
        "pq,Qkq->Qpk",
        &[(&phi, &nn), (&blk(&bh, occ, (0, n)), &[q, no, n])],
    );
    let kq = e(
        "Qpk,pq->Qkq",
        &[(&blk(&bh, (0, n), occ), &[q, n, no]), (&phi, &nn)],
    );
    for qq in 0..q {
        for p in 0..n {
            for s in 0..n {
                g[(qq * n + p) * n + s] += 2.0 * phi[p * n + s] * dh[qq];
            }
        }
        for k in 0..no {
            for l in 0..no {
                let delta = if k == l { 1.0 } else { 0.0 };
                g[(qq * n + k) * n + l] +=
                    4.0 * dh[qq] * delta - 2.0 * bh[(qq * n + l) * n + k] + 2.0 * ph[qq] * delta;
            }
        }
        for p in 0..n {
            for k in 0..no {
                g[(qq * n + p) * n + k] -= pk[(qq * n + p) * no + k];
                g[(qq * n + k) * n + p] -= kq[(qq * no + k) * n + p];
            }
        }
    }
    let yq = e("kicd,Qkc->Qid", &[(&u, &t4), (&bov, &qov)]);
    let vq = e("klac,Qlc->Qka", &[(&u, &t4), (&bov, &qov)]);
    let add = |g: &mut Vec<f64>, r: (usize, usize), c: (usize, usize), t: &[f64], s: f64| {
        for qq in 0..q {
            for p in 0..r.1 {
                for w in 0..c.1 {
                    g[(qq * n + r.0 + p) * n + c.0 + w] += s * t[(qq * r.1 + p) * c.1 + w];
                }
            }
        }
    };
    add(
        &mut g,
        vir,
        vir,
        &e("ia,Qid->Qad", &[(&x.l1, &[o, v]), (&yq, &qov)]),
        1.0,
    );
    add(
        &mut g,
        act,
        act,
        &e("ia,Qka->Qki", &[(&x.l1, &[o, v]), (&vq, &qov)]),
        -1.0,
    );
    add(
        &mut g,
        vir,
        act,
        &e("ijab,Qbj->Qai", &[(&x.l2, &t4), (&bvo, &qvo)]),
        2.0,
    );
    add(
        &mut g,
        vir,
        vir,
        &e(
            "ijab,ijcd,Qbd->Qac",
            &[(&x.l2, &t4), (&x.t2, &t4), (&bvv, &qvv)],
        ),
        2.0,
    );
    add(
        &mut g,
        act,
        act,
        &e("klij,Qlj->Qki", &[(&wh, &o4), (&boo, &qoo)]),
        2.0,
    );
    add(
        &mut g,
        act,
        act,
        &e("kiac,Qac->Qki", &[(&i1, &t4), (&bvv, &qvv)]),
        1.0,
    );
    add(
        &mut g,
        vir,
        vir,
        &e("kiac,Qki->Qac", &[(&i1, &t4), (&boo, &qoo)]),
        1.0,
    );
    add(
        &mut g,
        vir,
        vir,
        &e("aikc,Qki->Qac", &[(&i2, &voov), (&boo, &qoo)]),
        -1.0,
    );
    add(
        &mut g,
        act,
        act,
        &e("aikc,Qac->Qki", &[(&i2, &voov), (&bvv, &qvv)]),
        -1.0,
    );
    add(
        &mut g,
        vir,
        act,
        &e("aikc,Qkc->Qai", &[(&i2, &voov), (&bov, &qov)]),
        2.0,
    );
    // Λ1: the dressed generalized Fock's commutator.
    let hht = e("pq->qp", &[(&hh, &nn)]);
    let c1 = e("pr,rq->pq", &[(&hht, &nn), (&dhat, &nn)]);
    let c2 = e("pr,rq->pq", &[(&dhat, &nn), (&hht, &nn)]);
    let c3 = e("Qrp,Qrq->pq", &[(&bh, &qnn), (&g, &qnn)]);
    let c4 = e("Qpr,Qqr->pq", &[(&g, &qnn), (&bh, &qnn)]);
    let mut g1 = vec![0.0; o * v];
    for i in 0..o {
        for a in 0..v {
            let y = (no + a) * n + f + i;
            g1[a + v * i] = c1[y] - c2[y] + c3[y] - c4[y];
        }
    }
    let max = |t: &[f64]| t.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    (g1, [max(&hh), max(&dhat), max(&bh), max(&g)])
}

/// The MO store's three blocks of [`Inputs1`]'s B, every occupied
/// orbital's, and `B̃_vv`'s host slab, `B̃_Q,ac` at `Q + n_aux (c + n_vir a)`.
fn store1(x: &Inputs1) -> ([Vec<f64>; 3], Vec<f64>) {
    let (q, f, o, v) = DIMS1;
    let (no, n) = (f + o, f + o + v);
    let (mut oo, mut vo, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    for qq in 0..q {
        let at = |p: usize, r: usize| x.b[(qq * n + p) * n + r];
        for i in 0..no {
            for j in 0..=i {
                oo.push(at(i, j));
            }
        }
        for i in 0..no {
            for a in 0..v {
                vo.push(at(no + a, i));
            }
        }
        for a in 0..v {
            for c in 0..=a {
                vv.push(at(no + a, no + c));
            }
        }
    }
    let mut b_vv = vec![0.0; q * v * v];
    for qq in 0..q {
        let at = |p: usize, r: usize| x.b[(qq * n + p) * n + r];
        for a in 0..v {
            for c in 0..v {
                // B̃_ac = B_ac − Σ_k t_k^a B_kc.
                let dressed: f64 = at(no + a, no + c)
                    - (0..o)
                        .map(|k| x.t1[a + v * k] * at(f + k, no + c))
                        .sum::<f64>();
                b_vv[qq + q * (c + v * a)] = dressed;
            }
        }
    }
    ([oo, vo, vv], b_vv)
}

/// The budget, each logical GPU's ring and its `[t1, t2, λ1, λ2]`.
type On<'a, 'l> = (&'a Budget<'l>, &'a [ForkStream], &'a [[DeviceBuf<f64>; 4]]);

/// Λ1's residual g1 from `phase` dealt over the first `gpus` of `held`:
/// the ladder's part of Γ̃3 by `run_ladder_share`, then
/// `run_lambda_share`'s shares gathered. `inputs` is the MO store's
/// blocks, `B̃_vv`'s slab and h.
fn lambda_one(
    (budget, rings, amps): On<'_, '_>,
    held: &mut [std::sync::MutexGuard<'_, GpuResources>],
    phase: fb_cc::ccsd::density::DensityPhase,
    gpus: usize,
    (store, b_vv, hm): ([&[f64]; 3], &[f64], &[f64]),
) -> Vec<f64> {
    let (q, _, o, v) = DIMS1;
    let mut lad = vec![f64::NAN; q * v * v];
    let dealt = phase.deal_ladder(gpus, &mut lad);
    let work: Vec<_> = (held.iter_mut().zip(amps).zip(rings).zip(dealt))
        .take(gpus)
        .enumerate()
        .map(|(k, (((h, a), ring), tasks))| {
            let h = &mut **h;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            h.stream().fill(&mut scratch, 0xFF).unwrap();
            let staging = budget.pinned::<f64>(k, phase.staging_len());
            let landing = budget.pinned::<f64>(k, phase.landing_len());
            (k, h, a, ring, scratch, staging, landing, tasks)
        })
        .collect();
    fan_out(
        work,
        |(k, h, a, ring, mut scratch, staging, landing, mut tasks)| {
            let ends = phase.run_ladder_share(
                (k, gpus),
                h,
                ring,
                staging,
                landing,
                b_vv,
                &a[1],
                &a[3],
                &mut scratch,
                &mut tasks,
            )?;
            drop(ends);
            Ok(())
        },
    )
    .unwrap();
    let mut shares = vec![f64::NAN; phase.batch_tasks() * o * v];
    let dealt = phase.deal_lambda(gpus, &mut shares);
    let work: Vec<_> = (held.iter_mut().zip(amps).zip(rings).zip(dealt))
        .take(gpus)
        .enumerate()
        .map(|(k, (((h, a), ring), tasks))| {
            let h = &mut **h;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            h.stream().fill(&mut scratch, 0xFF).unwrap();
            let staging = budget.pinned::<f64>(k, phase.staging_len());
            let landing = budget.pinned::<f64>(k, phase.landing_len());
            (k, h, a, ring, scratch, staging, landing, tasks)
        })
        .collect();
    let lad = &lad;
    fan_out(
        work,
        |(k, h, a, ring, mut scratch, staging, landing, mut tasks)| {
            let ends = phase.run_lambda_share(
                (k, gpus),
                h,
                ring,
                staging,
                landing,
                store,
                lad,
                hm,
                &a[0],
                &a[1],
                &a[2],
                &a[3],
                &mut scratch,
                &mut tasks,
            )?;
            drop(ends);
            Ok(())
        },
    )
    .unwrap();
    let mut g1 = vec![f64::NAN; o * v];
    phase.gather_lambda(&shares, &mut g1);
    g1
}

/// Λ1's residual g1, from `DensityPhase::run_lambda_share` over the
/// ladder's part of Γ̃3 from `run_ladder_share`, at the widest one-GPU cut,
/// the least (aux batches of one row, the ladder's rows one virtual wide)
/// and both over two logical GPUs of one card, against the host's dense
/// evaluation and the widest run, within the issue's bar: `o v ε` times
/// the product of each of the page's four terms' operands' largest
/// elements, `𝒯(h)` with D̃ twice and B̃ with Γ̃3 twice.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "one run over every placement")]
fn lambda_ones_residual_matches_the_hosts_dense_terms() {
    use fb_cc::ccsd::density::DensityPhase;
    let (q, f, o, v) = DIMS1;
    let x = inputs1();
    let (g1_ref, [hh, dhat, bh, gh]) = host1(&x);
    let bar = (o * v) as f64 * f64::EPSILON * 2.0 * (hh * dhat + bh * gh);
    let biggest = g1_ref.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    assert!(biggest > 1.0, "g1 is not trivial: {biggest}");

    let (store, b_vv) = store1(&x);
    let store = [&store[0][..], &store[1][..], &store[2][..]];

    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let amps: Vec<_> = (held.iter().enumerate())
        .map(|(k, h)| [&x.t1, &x.t2, &x.l1, &x.l2].map(|y| upload(&budget, k, h.stream(), y)))
        .collect();
    let rings = [ForkStream::new(0), ForkStream::new(0)];
    let on = (&budget, &rings[..], &amps[..]);
    let mut run = |phase: DensityPhase, gpus: usize| {
        lambda_one(on, &mut held, phase, gpus, (store, &b_vv, &x.h))
    };

    let widest = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    let one = run(widest, 1);
    assert_within("Λ1, widest", &one, &g1_ref, bar);
    let least = DensityPhase::new(q, f, o, v, DensityPhase::least_bytes(q, f, o, v)).unwrap();
    assert_eq!(least.batch(), 1, "batches of one aux row");
    for (phase, gpus, what) in [
        (least, 1, "least"),
        (widest, 2, "widest, 2 GPUs"),
        (least, 2, "least, 2 GPUs"),
    ] {
        let g1 = run(phase, gpus);
        assert_within(&format!("Λ1, {what}"), &g1, &g1_ref, bar);
        assert_within(&format!("Λ1, {what}, widest"), &g1, &one, bar);
    }
}

/// The left sigma's switch (`docs/eom_ccsd.md`, "The left sigma"): the
/// [`homogeneous`](LambdaPhase::homogeneous) Λ phase's rows of `Ŝ^Λ` and
/// [`DensityPhase::homogeneous`](fb_cc::ccsd::density::DensityPhase::homogeneous)'s
/// Λ1 residual at the seeded λ are the ground state's at λ less its at
/// `λ = 0`, `g(λ) − g(0)`, within three runs' rounding, each the bar of
/// its own test against the host (the issue's bar on g2, Λ1's on g1); and
/// at `λ = 0` they are zero, every element exactly, so no term that does
/// not hold λ is left on. One GPU, the widest cut, which the other tests
/// hold every placement to.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_homogeneous_phases_are_g_at_lambda_less_g_at_zero() {
    use fb_cc::ccsd::density::DensityPhase;
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let ring = [ForkStream::new(0)];
    let exactly_zero = |what: &str, got: &[f64]| {
        let at = got.iter().position(|&y| y != 0.0);
        assert!(at.is_none(), "{what}: element {at:?} is not zero");
    };

    // Λ2's rows.
    let (q, o, v) = DIMS;
    let len2 = o * o * v * v;
    let x = inputs();
    let (_, largest) = host(&x);
    let bar = 3.0 * issue_bar(&largest);
    let zero = Inputs {
        l1: vec![0.0; o * v],
        l2: vec![0.0; len2],
        ..x.clone()
    };
    let full = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
    let left = full.homogeneous();
    let rows = |phase: LambdaPhase, x: &Inputs| {
        let h = &*held[0];
        let r = Resident::new(&budget, 0, h.stream(), x);
        let mut scratch = budget.device::<f64>(0, phase.device_len());
        let mut out = budget.device::<f64>(0, phase.out_len());
        h.stream().fill(&mut scratch, 0xFF).unwrap();
        h.stream().fill(&mut out, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let staging = phase
            .run_share(
                (0, 1),
                h,
                &ring[0],
                staging,
                &x.vv,
                (&r.t2, &r.u),
                (&r.l1, &r.l2),
                (&r.g, &r.oo, &r.ov, &r.vo),
                (&r.f_ov, &r.fp_oo, &r.fp_vv),
                &mut scratch,
                &mut out,
            )
            .unwrap();
        drop(staging);
        let mut read = download(&budget, 0, h.stream(), &out);
        read.truncate(len2);
        read
    };
    let (at_l, at_0) = (rows(full, &x), rows(full, &zero));
    let want: Vec<f64> = at_l.iter().zip(&at_0).map(|(a, b)| a - b).collect();
    assert_within("Ŝ^Λ, homogeneous", &rows(left, &x), &want, bar);
    exactly_zero("Ŝ^Λ, homogeneous at λ = 0", &rows(left, &zero));

    // Λ1's residual.
    let (q, f, o, v) = DIMS1;
    let x = inputs1();
    let (_, [hh, dhat, bh, gh]) = host1(&x);
    let bar = 3.0 * (o * v) as f64 * f64::EPSILON * 2.0 * (hh * dhat + bh * gh);
    let zero = Inputs1 {
        l1: vec![0.0; o * v],
        l2: vec![0.0; o * o * v * v],
        ..x.clone()
    };
    let (store, b_vv) = store1(&x);
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let full = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    let left = full.homogeneous();
    let mut g1 = |phase: DensityPhase, x: &Inputs1| {
        let stream = held[0].stream();
        let amps = [[&x.t1, &x.t2, &x.l1, &x.l2].map(|y| upload(&budget, 0, stream, y))];
        lambda_one(
            (&budget, &ring[..], &amps[..]),
            &mut held,
            phase,
            1,
            (store, &b_vv, &x.h),
        )
    };
    let (at_l, at_0) = (g1(full, &x), g1(full, &zero));
    let want: Vec<f64> = at_l.iter().zip(&at_0).map(|(a, b)| a - b).collect();
    assert_within("Λ1, homogeneous", &g1(left, &x), &want, bar);
    exactly_zero("Λ1, homogeneous at λ = 0", &g1(left, &zero));
}

/// The rule of `docs/ccsd_gradient.md`, "The decisions": nothing past
/// `o² v²` and `n_aux n_mo²` is held. At any grant, from the least to
/// none, over shapes where `n_vir` is past, at and under `n_act`: a task's
/// block is at most `n_act` orbitals and `B̃_vv`'s rows at most `n_vir`,
/// so a task's `W`, `X`, `Y` and `ū` are never past the adjoints', and
/// the whole scratch, beside `λ1` and `λ2` within the grant, is a fixed
/// count of tensors of `o² max(o, v)²` (`W̄` is `o⁴`) and of `n_aux n_mo²`
/// (`B̃_vv`, `Z̄`, `V̄` and the contractions' copies of the slabs' rows). Γ̃3 is the density phase's,
/// whose own cut holds it to aux batches of rows
/// (`density_device.rs::the_cut_holds_nothing_past_t2_and_the_three_index_rows`).
/// With no device.
#[test]
fn the_cut_holds_nothing_past_t2_and_the_three_index_slabs() {
    for (q, o, v) in [(14, 3, 5), (40, 4, 4), (25, 6, 3), (60, 2, 30)] {
        let resident = 8 * LambdaPhase::resident_len(o, v);
        let least = resident + LambdaPhase::bytes(q, o, v, 1, 1);
        let m = o * o * o.max(v) * o.max(v);
        let bound = 10 * m + 4 * q * (o + v) * (o + v);
        for grant in [least, least + least / 3, 4 * least, 64 * least, usize::MAX] {
            let phase = LambdaPhase::new(q, o, v, grant).unwrap();
            let (w, nv) = (phase.width(), phase.vir_width());
            assert!(
                (1..=o).contains(&w) && (1..=v).contains(&nv),
                "({q}, {o}, {v}) at {grant}"
            );
            assert!(resident + 8 * phase.device_len() <= grant);
            assert!(
                phase.device_len() <= bound,
                "({q}, {o}, {v}) at {grant}: {} past {bound}",
                phase.device_len()
            );
            assert!(phase.staging_len() <= q * v * v);
        }
    }
}

/// λ mapped to PySCF's `l1` and `l2`, `(o, v)` orbitals.
fn pyscf(l1: &[f64], l2: &[f64], (o, v): (usize, usize)) -> (Vec<f64>, Vec<f64>) {
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    let mut m2 = vec![0.0; l2.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    m2[at(i, j, a, b)] = (2.0 * l2[at(i, j, a, b)] + l2[at(i, j, b, a)]) / 3.0;
                }
            }
        }
    }
    (l1.iter().map(|x| 0.5 * x).collect(), m2)
}

/// Water in cc-pVDZ, oxygen's 1s frozen: the Λ iteration on one GPU at
/// the CCSD iteration's amplitudes, at the `ccsd_lambda` step's widest
/// default cut and its default `tolerance`, 1e-9, its λ's norms against
/// PySCF's at 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_pyscfs_lambda() {
    const BAR: f64 = 1e-8;
    let row = "ccsd_h2o_ccpvdz";
    let energy = common::ccsd_case("h2o_ccpvdz_fc");
    let (ended, _, (t1, t2)) = common::ccsd(row, &energy, 100);
    ended.expect("the CCSD iteration converges");
    let (store, eps, _) = common::ccsd_store(row);
    let (core_h, c_mo) = common::ccsd_core(row);
    let n = |key: &str| energy[key].as_u64().unwrap() as usize;
    let (f, o, v, q) = (n("frozen"), n("nocc"), n("nvir"), n("naux"));
    let cut = Cut::extents(q, (f, o, v)).expect("within 32 bits");
    let phases = lambda::phases(&cut, lambda::wide(&cut)).unwrap();
    let t = lambda::layout_of(&cut, &phases, common::SPACE);

    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("ccsd_lambda");
    let mut gpu = gpus[0].lock().unwrap();
    let (core_h, c_mo) = (
        upload(&budget, 0, gpu.stream(), &core_h),
        upload(&budget, 0, gpu.stream(), &c_mo),
    );
    let mut work = lambda::Work::budget(lambda::Work::lens(&cut, &phases), &budget);
    budget.scratch(0, Kind::Device, t.device.bytes());
    budget.scratch(0, Kind::Pinned, t.pinned.bytes());
    ledger.finish(&["ccsd_lambda"], &[vec![]]).unwrap();
    let lease = ledger.lease("ccsd_lambda");
    let mut on = [lambda::gpu_of(
        &lease,
        0,
        lambda::layout_of(&cut, &phases, common::SPACE),
    )];
    let mut zero = lambda::gpu0_of(&lease, t);
    let ring = ForkStream::new(0);
    let ctx = lambda::Context {
        cut,
        phases,
        eps: &eps,
        store: [&store[0], &store[1], &store[2]],
    };
    let (mut l1, mut l2) = (vec![0.0; o * v], vec![0.0; cut.l2()]);
    let ended = lambda::iterate(
        &ctx,
        (&mut [&mut *gpu], &[&ring]),
        (&mut on, &mut zero),
        &mut work,
        (&t1, &t2),
        (&core_h, &c_mo),
        (&mut l1, &mut l2),
        &lambda::Options {
            tolerance: 1e-9,
            max_iterations: 100,
            diis_space: common::SPACE,
        },
    )
    .expect("the Λ iteration converges");
    println!(
        "{} Λ iterations; {:?}",
        ended.iterations,
        (ended.update, ended.update_norm)
    );

    let case = common::ccsd_gradient_case("h2o_ccpvdz_fc");
    assert_eq!(
        (case["nocc"].as_u64(), case["nvir"].as_u64()),
        (Some(o as u64), Some(v as u64))
    );
    let norm = |x: &[f64]| x.iter().map(|y| y * y).sum::<f64>().sqrt();
    let (l1, l2) = pyscf(&l1, &l2, (o, v));
    for (what, got, key) in [("l1", norm(&l1), "l1_norm"), ("l2", norm(&l2), "l2_norm")] {
        let want = case[key].as_f64().unwrap();
        let miss = (got - want).abs();
        println!("h2o_ccpvdz_fc |{what}|: {got:.12} against {want:.12}, {miss:.1e}");
        assert!(miss <= BAR, "|{what}|: {got} against {want}");
    }
}
