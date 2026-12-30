//! The CCSD residual phase, `fb_cc::ccsd::residual`, on GPU 0 (tier 4),
//! against the host's dense evaluation of `docs/ccsd.md`'s formulas, those
//! of `steps/tests/data/ccsd_dense.py`'s `residuals`, over seeded dressed
//! blocks, `t2`, `u` and Fock blocks: every placement's Ŝ and `Ω_i^a`
//! (the widest one-GPU run, blocks of one and two orbitals, `B̃_vv`
//! streamed or read in place from a device copy, two logical GPUs of one
//! card) within the term's rounding and
//! each against the widest run; the start's energy against
//! `fb_mp2::PairPhase`'s on the same slab; the update, `u`, Φ and the
//! energy against the host's; Ω formed on gpu0, the other GPU's rows
//! placed there and the permute-add's sum, against the host's gather and
//! sum, exactly; and a grant a byte under the least refused.
//!
//! **The bar** of an element is the forward error bound of a sum of
//! products, `n ε Σ|products|`, summed over the terms that reach it: the
//! host evaluates each term a second time over the operands' and the
//! coefficients' magnitudes, which gives `Σ|products|` an element, and `n`
//! is the longest chain of additions an element of any term takes, the
//! nested sums' lengths and the terms' count, `2 n_aux + 3 o v + o² + v² +
//! 32`. It holds whatever order a gemm adds in, fused or not. The bar
//! asserted is the tighter of it and the issue's, `o v ε` times the
//! product of each term's operands' largest elements summed over the
//! page's terms ([`issue_bars`]), a scalar for Ŝ and one for `Ω_i^a`. A wrong
//! sign, factor or index on any term moves an element by the term's size,
//! `1e-1` and more on these numbers, against bars near `1e-13`.

#![expect(clippy::unwrap_used, clippy::print_stdout, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_cc::ccsd::residual::{Energies, Operands, ResidualPhase};
use fb_cc::ccsd::{Share, Vector, Vv};
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::max_abs;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream, part};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::testing::{download, ledger, upload};
use fb_mp2::PairPhase;

/// `n_aux`, `n_act`, `n_vir`: three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals, so a virtual block of two
/// does too.
const DIMS: (usize, usize, usize) = (10, 3, 5);

/// The phase's operands on the host, in `docs/ccsd.md`'s layouts.
struct Inputs {
    t1: Vec<f64>,
    t2: Vec<f64>,
    u: Vec<f64>,
    g: Vec<f64>,
    oo: Vec<f64>,
    ov: Vec<f64>,
    vo: Vec<f64>,
    vv: Vec<f64>,
    f_ov: Vec<f64>,
    f_vo: Vec<f64>,
    fp_oo: Vec<f64>,
    fp_vv: Vec<f64>,
    eps_occ: Vec<f64>,
    eps_vir: Vec<f64>,
}

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(o: usize, v: usize, i: usize, j: usize, a: usize, b: usize) -> usize {
    b + v * (a + v * (j + o * i))
}

/// Seeded dressed blocks, Fock blocks and orbital energies, `t1`, and a
/// `t2` with `t_ij^ab = t_ji^ba`; `u` and `(ia|jb)` from them by the
/// page's formulas.
fn inputs() -> Inputs {
    let (q, o, v) = DIMS;
    let s = Seeded::splitmix64(5).uniform(o * o * v * v);
    let mut t2 = vec![0.0; o * o * v * v];
    let mut u = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    t2[at(o, v, i, j, a, b)] =
                        0.25 * (s[at(o, v, i, j, a, b)] + s[at(o, v, j, i, b, a)]);
                }
            }
        }
    }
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
    let ov = Seeded::splitmix64(11).uniform(o * v * q);
    let mut g = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    g[at(o, v, i, j, a, b)] = (0..q)
                        .map(|p| ov[p + q * (a + v * i)] * ov[p + q * (b + v * j)])
                        .sum();
                }
            }
        }
    }
    Inputs {
        t1: Seeded::splitmix64(3)
            .uniform(o * v)
            .iter()
            .map(|x| 0.1 * x)
            .collect(),
        t2,
        u,
        g,
        oo: Seeded::splitmix64(13).uniform(o * o * q),
        ov,
        vo: Seeded::splitmix64(17).uniform(o * v * q),
        vv: Seeded::splitmix64(19).uniform(v * v * q),
        f_ov: Seeded::splitmix64(23).uniform(o * v),
        f_vo: Seeded::splitmix64(29).uniform(v * o),
        fp_oo: Seeded::splitmix64(31).uniform(o * o),
        fp_vv: Seeded::splitmix64(37).uniform(v * v),
        eps_occ: Seeded::splitmix64(41)
            .uniform(o)
            .iter()
            .map(|x| -1.5 + 0.5 * x)
            .collect(),
        eps_vir: Seeded::splitmix64(43)
            .uniform(v)
            .iter()
            .map(|x| 1.0 + 0.5 * x)
            .collect(),
    }
}

/// The page's Ŝ (`o × o × v × v`) and `Ω_i^a` (`o × v`), term by term,
/// with `m` applied to every operand and coefficient: the identity gives
/// the residuals, `f64::abs` the sums of the products' magnitudes the bar
/// is taken from.
fn host(x: &Inputs, m: fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
    let (q, o, v) = DIMS;
    let t4 = |t: &[f64], i, j, a, b| m(t[at(o, v, i, j, a, b)]);
    let oo = |i: usize, k: usize, p: usize| m(x.oo[p + q * (k + o * i)]);
    let ov = |i: usize, a: usize, p: usize| m(x.ov[p + q * (a + v * i)]);
    let vo = |i: usize, a: usize, p: usize| m(x.vo[p + q * (a + v * i)]);
    let vv = |a: usize, c: usize, p: usize| m(x.vv[p + q * (c + v * a)]);
    let (t2, u, g) = (&x.t2, &x.u, &x.g);
    let sum = |n: usize, f: &dyn Fn(usize) -> f64| (0..n).map(f).sum::<f64>();

    // Singles.
    let mut r1 = vec![0.0; o * v];
    let z = |i, d, p| {
        sum(o * v, &|kc| {
            t4(u, kc / v, i, kc % v, d) * ov(kc / v, kc % v, p)
        })
    };
    let tk = |i, k, l, c| sum(q, &|p| oo(i, k, p) * ov(l, c, p));
    for i in 0..o {
        for a in 0..v {
            let a1 = sum(v * q, &|dp| vv(a, dp / q, dp % q) * z(i, dp / q, dp % q));
            let b1 = m(-1.0)
                * sum(o * o * v, &|klc| {
                    let (k, l, c) = (klc / (o * v), klc / v % o, klc % v);
                    t4(u, k, l, a, c) * tk(i, k, l, c)
                });
            let c1 = sum(o * v, &|kc| t4(u, i, kc / v, a, kc % v) * m(x.f_ov[kc]));
            let d1 = m(x.f_vo[i + o * a]);
            r1[a + v * i] = a1 + b1 + c1 + d1;
        }
    }

    // Doubles.
    let kiac = |k, i, a, c| sum(q, &|p| oo(i, k, p) * vv(a, c, p));
    let xk = |k, i, a, c| {
        kiac(k, i, a, c)
            + m(-0.5)
                * sum(o * v, &|ld| {
                    t4(t2, ld / v, i, a, ld % v) * t4(g, k, ld / v, ld % v, c)
                })
    };
    let ell = |l, d, k, c| m(2.0) * t4(g, l, k, d, c) + m(-1.0) * t4(g, l, k, c, d);
    let y = |a, i, k, c| {
        m(2.0) * sum(q, &|p| vo(i, a, p) * ov(k, c, p))
            + m(-1.0) * kiac(k, i, a, c)
            + m(0.5)
                * sum(o * v, &|ld| {
                    t4(u, i, ld / v, a, ld % v) * ell(ld / v, ld % v, k, c)
                })
    };
    let w = |k, l, i, j| {
        sum(q, &|p| oo(i, k, p) * oo(j, l, p))
            + sum(v * v, &|cd| {
                t4(t2, i, j, cd / v, cd % v) * t4(g, k, l, cd / v, cd % v)
            })
    };
    // The intermediates tabulated, so each is formed once.
    let mut xt = vec![0.0; o * o * v * v];
    let mut yt = vec![0.0; o * o * v * v];
    let mut wt = vec![0.0; o * o * o * o];
    for k in 0..o {
        for i in 0..o {
            for a in 0..v {
                for c in 0..v {
                    xt[at(o, v, k, i, a, c)] = xk(k, i, a, c);
                    yt[at(o, v, k, i, a, c)] = y(a, i, k, c);
                }
            }
            for l in 0..o {
                for j in 0..o {
                    wt[j + o * (i + o * (l + o * k))] = w(k, l, i, j);
                }
            }
        }
    }
    let mut s = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let aibj = sum(q, &|p| vo(i, a, p) * vo(j, b, p));
                    let b2 = sum(o * o, &|kl| {
                        t4(t2, kl / o, kl % o, a, b) * wt[j + o * (i + o * kl)]
                    });
                    let c2 = m(-0.5)
                        * sum(o * v, &|kc| {
                            t4(t2, kc / v, j, b, kc % v) * xt[at(o, v, kc / v, i, a, kc % v)]
                        })
                        + m(-1.0)
                            * sum(o * v, &|kc| {
                                t4(t2, kc / v, j, a, kc % v) * xt[at(o, v, kc / v, i, b, kc % v)]
                            });
                    let d2 = m(0.5)
                        * sum(o * v, &|kc| {
                            t4(u, j, kc / v, b, kc % v) * yt[at(o, v, kc / v, i, a, kc % v)]
                        });
                    let e2 = sum(v, &|c| t4(t2, i, j, a, c) * m(x.fp_vv[c + v * b]))
                        + m(-1.0) * sum(o, &|k| t4(t2, i, k, a, b) * m(x.fp_oo[j + o * k]));
                    s[at(o, v, i, j, a, b)] = m(0.5) * (aibj + b2) + c2 + d2 + e2;
                }
            }
        }
    }
    (s, r1)
}

/// `n` of the bar: the longest chain of additions an element takes.
fn chain() -> f64 {
    let (q, o, v) = DIMS;
    (2 * q + 3 * o * v + o * o + v * v + 32) as f64
}

/// One logical GPU's copy of the resident operands.
struct Resident {
    t2: DeviceBuf<f64>,
    u: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    oo: DeviceBuf<f64>,
    ov: DeviceBuf<f64>,
    vo: DeviceBuf<f64>,
    f_ov: DeviceBuf<f64>,
    f_vo: DeviceBuf<f64>,
    fp_oo: DeviceBuf<f64>,
    fp_vv: DeviceBuf<f64>,
}

impl Resident {
    fn new(budget: &Budget<'_>, k: usize, stream: &Stream, x: &Inputs) -> Self {
        let up = |values: &[f64]| upload(budget, k, stream, values).unwrap();
        Self {
            t2: up(&x.t2),
            u: up(&x.u),
            g: up(&x.g),
            oo: up(&x.oo),
            ov: up(&x.ov),
            vo: up(&x.vo),
            f_ov: up(&x.f_ov),
            f_vo: up(&x.f_vo),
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
    let ledger = ledger(&vec![0; n]).unwrap();
    (ledger, (0..n).map(|k| GpuResources::new(k, 0)).collect())
}

/// Every element of `got` within `scale` times its bar of `expected`, the
/// bar `ε n` times `magnitude`'s element.
// Not fb_core::testing::assert_within: each element's bar is its own.
fn assert_within(
    what: &str,
    got: &[f64],
    expected: &[f64],
    (magnitude, issue): (&[f64], f64),
    scale: f64,
) {
    let (mut worst, mut largest) = (0.0f64, 0.0f64);
    for (at, ((g, e), m)) in got.iter().zip(expected).zip(magnitude).enumerate() {
        let bound = scale * f64::EPSILON * chain() * m;
        let bar = bound.min(scale * issue);
        assert!(
            (g - e).abs() <= bar,
            "{what}: element {at} is {g}, against {e}, past its bar {bar:.1e}"
        );
        worst = worst.max((g - e).abs() / bar);
        largest = largest.max((g - e).abs());
    }
    println!(
        "{what}: the largest error {largest:.1e}, {worst:.2e} of its bar; the issue's bar {:.1e}",
        scale * issue
    );
}

/// The issue's bars, Ŝ's and `Ω_i^a`'s: `o v ε` times the product of each
/// term's operands' largest elements, and its coefficient's, summed over
/// the page's terms (`docs/ccsd.md`, "The bars"). A term that is a sum of
/// products (W's two, X's, Y's three) counts each product; `L_ldkc`'s
/// largest element is at most three of `(ia|jb)`'s.
fn issue_bars(x: &Inputs) -> (f64, f64) {
    let (_, o, v) = DIMS;
    let (t, u, g) = (max_abs(&x.t2), max_abs(&x.u), max_abs(&x.g));
    let (oo, ov, vo, vv) = (
        max_abs(&x.oo),
        max_abs(&x.ov),
        max_abs(&x.vo),
        max_abs(&x.vv),
    );
    let (f_ov, f_vo, fp_oo, fp_vv) = (
        max_abs(&x.f_ov),
        max_abs(&x.f_vo),
        max_abs(&x.fp_oo),
        max_abs(&x.fp_vv),
    );
    let unit = (o * v) as f64 * f64::EPSILON;
    // A1, B1, C1, D1.
    let singles = vv * u * ov + u * oo * ov + u * f_ov + f_vo;
    // ½ (ai|bj)~, ½ B2, C2 (its two terms, ½ and 1), D2, E2.
    let x_max = oo * vv + 0.5 * t * g;
    let y_max = 2.0 * vo * ov + oo * vv + 0.5 * u * 3.0 * g;
    let doubles = 0.5 * vo * vo
        + 0.5 * t * (oo * oo + t * g)
        + 1.5 * t * x_max
        + 0.5 * u * y_max
        + t * (fp_vv + fp_oo);
    (unit * doubles, unit * singles)
}

/// Every placement's Ŝ and `Ω_i^a` against the host's dense evaluation,
/// and against the widest one-GPU run, within the bar of the module's
/// head (twice it against the widest run, each within it of the exact
/// one): the widest run (one task, `B̃_vv` resident), blocks of two
/// orbitals (a ragged last one), blocks of one, `B̃_vv` streamed a
/// virtual row and two at a time, and the widest and the narrowest dealt
/// over two logical GPUs of one card, each GPU's share on its own thread.
///
/// Every scratch and result starts as NaN bytes, so a task that read what
/// it did not write, a row a share did not write, or a row taken from the
/// wrong GPU's result fails. The host's [`ResidualPhase::omega`] over the
/// gathered result and a seeded ladder is then `Ω^lad + Ŝ + Ŝᵀ` exactly.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every placement against the one host reference and the one widest run"
)]
fn every_placements_residual_matches_the_hosts_dense_terms() {
    let (q, o, v) = DIMS;
    let x = inputs();
    let (s_ref, r1_ref) = host(&x, |y| y);
    let (s_abs, r1_abs) = host(&x, f64::abs);
    let (s_issue, r1_issue) = issue_bars(&x);
    let largest = s_ref
        .iter()
        .chain(&r1_ref)
        .fold(0.0f64, |m, y| m.max(y.abs()));
    assert!(largest > 1.0, "the residuals are not trivial: {largest}");

    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let resident: Vec<_> = (held.iter().enumerate())
        .map(|(k, h)| Resident::new(&budget, k, h.stream(), &x))
        .collect();
    let rings = [ForkStream::new(0), ForkStream::new(0)];

    // The gathered result of `phase` dealt over the first `n` GPUs.
    let mut dealt = |phase: ResidualPhase, n: usize| {
        let work: Vec<_> = (held.iter_mut().zip(&resident).zip(&rings))
            .take(n)
            .enumerate()
            .map(|(k, ((h, r), ring))| {
                let h = &mut **h;
                let mut scratch = budget.device::<f64>(k, phase.device_len());
                let mut out = budget.device::<f64>(k, phase.out_len());
                h.stream().fill(&mut scratch, 0xFF).unwrap();
                h.stream().fill(&mut out, 0xFF).unwrap();
                let staging = budget.pinned::<f64>(k, phase.staging_len().max(1));
                let down = budget.pinned::<f64>(k, phase.out_len());
                // In place, B̃_vv's copy on this GPU.
                let d_vv = (phase.vir_width() == 0)
                    .then(|| upload(&budget, k, h.stream(), &x.vv).unwrap());
                (k, h, r, ring, scratch, out, staging, down, d_vv)
            })
            .collect();
        let shares = fan_out(
            work,
            |(k, h, r, ring, mut scratch, mut out, staging, down, d_vv)| {
                let vv = match &d_vv {
                    Some(d) => Vv::Device(part(d, 0, d.len())),
                    None => Vv::Host(&x.vv),
                };
                let staging = phase.run_share(
                    Share {
                        k,
                        n_gpus: n,
                        gpu: h,
                        ring,
                    },
                    staging,
                    vv,
                    &Operands {
                        t2: part(&r.t2, 0, r.t2.len()),
                        u: part(&r.u, 0, r.u.len()),
                        g: part(&r.g, 0, r.g.len()),
                        oo: part(&r.oo, 0, r.oo.len()),
                        ov: part(&r.ov, 0, r.ov.len()),
                        vo: part(&r.vo, 0, r.vo.len()),
                        f_ov: part(&r.f_ov, 0, r.f_ov.len()),
                        f_vo: part(&r.f_vo, 0, r.f_vo.len()),
                        fp_oo: part(&r.fp_oo, 0, r.fp_oo.len()),
                        fp_vv: part(&r.fp_vv, 0, r.fp_vv.len()),
                    },
                    &mut scratch,
                    &mut out,
                )?;
                drop(staging);
                let got = h.stream().download(down, &out)?.sync()?;
                Ok(got.to_vec())
            },
        )
        .unwrap();
        let mut gathered = vec![f64::NAN; phase.out_len()];
        phase.gather(&shares, &mut gathered);
        gathered
    };

    let widest = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    assert!(widest.resident() && widest.width() == o);
    let reference = dealt(widest, 1);
    let split = |r: &[f64]| (r[..o * o * v * v].to_vec(), r[o * o * v * v..].to_vec());
    let (s_one, r1_one) = split(&reference);
    assert_within("widest: Ŝ", &s_one, &s_ref, (&s_abs, s_issue), 1.0);
    assert_within("widest: Ω1", &r1_one, &r1_ref, (&r1_abs, r1_issue), 1.0);

    let cut = |w, nv| ResidualPhase::new(q, o, v, ResidualPhase::bytes(q, o, v, w, nv)).unwrap();
    let in_place =
        |w| ResidualPhase::in_place(q, o, v, ResidualPhase::bytes(q, o, v, w, 0)).unwrap();
    let placements = [
        (cut(2, v), 1, (2, v)),
        (cut(1, v), 1, (1, v)),
        (cut(1, 1), 1, (1, 1)),
        (cut(1, 2), 1, (1, 2)),
        (widest, 2, (o, v)),
        (cut(1, 1), 2, (1, 1)),
        (in_place(2), 1, (2, 0)),
        (in_place(1), 2, (1, 0)),
    ];
    for (phase, n, (w, nv)) in placements {
        assert_eq!(
            (phase.width(), phase.vir_width()),
            (w, nv),
            "the grant's cut"
        );
        let what = format!("width {w}, {nv} virtual rows, {n} GPU(s)");
        let (s, r1) = split(&dealt(phase, n));
        assert_within(&format!("{what}: Ŝ"), &s, &s_ref, (&s_abs, s_issue), 1.0);
        assert_within(
            &format!("{what}: Ω1"),
            &r1,
            &r1_ref,
            (&r1_abs, r1_issue),
            1.0,
        );
        assert_within(
            &format!("{what}: Ŝ, widest"),
            &s,
            &s_one,
            (&s_abs, s_issue),
            2.0,
        );
        assert_within(
            &format!("{what}: Ω1, widest"),
            &r1,
            &r1_one,
            (&r1_abs, r1_issue),
            2.0,
        );
    }

    let ladder = Seeded::splitmix64(47).uniform(o * o * v * v);
    let mut omega = vec![f64::NAN; widest.out_len()];
    widest.omega(&ladder, &reference, &mut omega);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let e = at(o, v, i, j, a, b);
                    let sum = ladder[e] + s_one[e] + s_one[at(o, v, j, i, b, a)];
                    assert_eq!(omega[e].to_bits(), sum.to_bits(), "Ω ({i}, {j}, {a}, {b})");
                }
            }
        }
    }
    assert_eq!(
        omega[o * o * v * v..],
        r1_one[..],
        "Ω1 as the phase left it"
    );
}

/// Ω formed on gpu0 is the host's, bit for bit, on one GPU and dealt over
/// two logical GPUs of one card, at the widest blocks and at blocks of
/// one orbital: gpu0's rows kept in its result, every other GPU's down,
/// up to gpu0 and copied in by task ([`ResidualPhase::gather_rest`]), and
/// `Ω^lad + Ŝ + Ŝᵀ` added there ([`ResidualPhase::sum`]), against every
/// GPU's rows down, the host's [`ResidualPhase::gather`] and
/// [`ResidualPhase::omega`] over the same seeded `Ω^lad`. The rows are
/// one run's either way, the placing copies, and the sum's two adds an
/// element are the host's in its order, each exact to its rounding. The
/// rows gpu0 is given up are NaN where its own tasks' are, and Ω's
/// singles NaN on entry, so a row taken from the wrong GPU or one not
/// written shows.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn omega_formed_on_gpu0_is_the_hosts_exactly() {
    let (q, o, v) = DIMS;
    let x = inputs();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let resident: Vec<_> = (held.iter().enumerate())
        .map(|(k, h)| Resident::new(&budget, k, h.stream(), &x))
        .collect();
    let ladder = Seeded::splitmix64(47).uniform(o * o * v * v);
    let widest = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let narrowest = ResidualPhase::new(q, o, v, ResidualPhase::bytes(q, o, v, 1, v)).unwrap();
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
            phase
                .run_share(
                    Share {
                        k,
                        n_gpus: n,
                        gpu: h,
                        ring: &ForkStream::new(0),
                    },
                    staging,
                    Vv::Host(&x.vv),
                    &Operands {
                        t2: part(&r.t2, 0, r.t2.len()),
                        u: part(&r.u, 0, r.u.len()),
                        g: part(&r.g, 0, r.g.len()),
                        oo: part(&r.oo, 0, r.oo.len()),
                        ov: part(&r.ov, 0, r.ov.len()),
                        vo: part(&r.vo, 0, r.vo.len()),
                        f_ov: part(&r.f_ov, 0, r.f_ov.len()),
                        f_vo: part(&r.f_vo, 0, r.f_vo.len()),
                        fp_oo: part(&r.fp_oo, 0, r.fp_oo.len()),
                        fp_vv: part(&r.fp_vv, 0, r.fp_vv.len()),
                    },
                    &mut scratch,
                    &mut out,
                )
                .unwrap();
            let read = download(&budget, k, h.stream(), &out).unwrap();
            outs.push((out, read));
        }
        let shares: Vec<&[f64]> = outs.iter().map(|(_, read)| &read[..]).collect();
        let mut gathered = vec![f64::NAN; phase.out_len()];
        phase.gather(&shares, &mut gathered);
        let mut want = vec![f64::NAN; phase.out_len()];
        phase.omega(&ladder, &gathered, &mut want);

        let gpu0 = &*held[0];
        let nan = vec![f64::NAN; phase.out_len()];
        let mut shares = shares;
        shares[0] = &nan;
        let mut rest = vec![f64::NAN; phase.out_len()];
        phase.gather(&shares, &mut rest);
        let rest = upload(&budget, 0, gpu0.stream(), &rest).unwrap();
        let out0 = &mut outs[0].0;
        phase.gather_rest(gpu0, n, &rest, out0).unwrap();
        let mut start = ladder.clone();
        start.resize(phase.out_len(), f64::NAN);
        let mut omega = upload(&budget, 0, gpu0.stream(), &start).unwrap();
        phase.sum(gpu0, &*out0, &mut omega).unwrap();
        let got = download(&budget, 0, gpu0.stream(), &omega).unwrap();
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits() && g.is_finite(),
                "{what}: element {at} is {g} on gpu0, {w} on the host"
            );
        }
    }
}

/// The start's energy, the DF-MP2 correlation energy, against
/// `fb_mp2::PairPhase`'s `E_os + E_ss` over the same `B_ov` slab and
/// orbital energies, within `o² v² ε |E_corr|`, the pair sum's rounding;
/// and the start's `t1` zero and `t2` the host's `(ia|jb) / D` within two
/// roundings of each element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_starts_energy_is_the_pair_phases() {
    let (q, o, v) = DIMS;
    let x = inputs();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    fb_mp2::check_library().unwrap();
    let held = gpus[0].lock().unwrap();
    let stream = held.stream();
    let (b_ov, eps_occ, eps_vir) = (
        upload(&budget, 0, stream, &x.ov).unwrap(),
        upload(&budget, 0, stream, &x.eps_occ).unwrap(),
        upload(&budget, 0, stream, &x.eps_vir).unwrap(),
    );

    let pairs_phase = PairPhase::new(q, o, v, usize::MAX).unwrap();
    let mut scratch = budget.device::<f64>(0, pairs_phase.device_len());
    let mut pairs = budget.device::<f64>(0, 2 * o * o);
    let staging = budget.pinned::<f64>(0, pairs_phase.staging_len());
    let ring = ForkStream::new(0);
    let staging = pairs_phase
        .run(
            &held,
            &ring,
            staging,
            &fb_mp2::Sources {
                b_ia: &x.ov,
                eps_occ: part(&eps_occ, 0, eps_occ.len()),
                eps_vir: part(&eps_vir, 0, eps_vir.len()),
            },
            &mut scratch,
            &mut pairs,
        )
        .unwrap();
    drop(staging);
    let [e_os, e_ss] = fb_mp2::sum(&download(&budget, 0, stream, &pairs).unwrap(), o);
    let e_mp2 = e_os + e_ss;

    let phase = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let (mut g, mut t1, mut t2, mut e) = (
        budget.device::<f64>(0, o * o * v * v),
        budget.device::<f64>(0, o * v),
        budget.device::<f64>(0, o * o * v * v),
        budget.device::<f64>(0, 1),
    );
    for buf in [&mut scratch, &mut g, &mut t1, &mut t2, &mut e] {
        stream.fill(buf, 0xFF).unwrap();
    }
    phase
        .start(
            &held,
            &b_ov,
            Energies {
                occ: &eps_occ,
                vir: &eps_vir,
            },
            &mut g,
            Vector {
                singles: &mut t1,
                doubles: &mut t2,
            },
            &mut scratch,
        )
        .unwrap();
    phase
        .energy(&held, &g, &t1, &t2, &mut e, &mut scratch)
        .unwrap();
    let e_start = download(&budget, 0, stream, &e).unwrap()[0];
    let bar = (o * o * v * v) as f64 * f64::EPSILON * e_mp2.abs();
    println!("start: E {e_start:.15}, the pair phase's {e_mp2:.15}, bar {bar:.1e}");
    assert!(e_mp2 < -0.1, "E_corr(MP2) = {e_mp2}");
    assert!(
        (e_start - e_mp2).abs() <= bar,
        "the start's E {e_start} against {e_mp2}"
    );

    assert!(
        download(&budget, 0, stream, &t1)
            .unwrap()
            .iter()
            .all(|&y| y == 0.0),
        "t1 is zero"
    );
    let got = download(&budget, 0, stream, &t2).unwrap();
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let at = at(o, v, i, j, a, b);
                    let d = x.eps_occ[i] + x.eps_occ[j] - x.eps_vir[a] - x.eps_vir[b];
                    let expected = x.g[at] / d;
                    // (ia|jb)'s q-term sum against the host's, then the
                    // division and the denominator's three additions.
                    let mag: f64 = (0..q)
                        .map(|p| (x.ov[p + q * (a + v * i)] * x.ov[p + q * (b + v * j)]).abs())
                        .sum();
                    let bar = (2 * q + 8) as f64 * f64::EPSILON * mag / d.abs();
                    assert!((got[at] - expected).abs() <= bar, "t2 ({i}, {j}, {a}, {b})");
                }
            }
        }
    }
}

/// The update, `u`, Φ and the energy against the host's on seeded
/// numbers: the update `t + Ω / D` within four roundings of `|t|` and
/// `|Ω / D|`, `u = 2 t2 − t2ᵀ` within one of `|u|`'s magnitudes, and Φ
/// and the energy within `n ε Σ|products|`, `n` their sums' lengths and
/// a few more.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "four quantities of one seeded update, each checked at the amplitudes the first one made"
)]
fn the_update_u_phi_and_the_energy_match_the_hosts() {
    let (q, o, v) = DIMS;
    let x = inputs();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let stream = held.stream();
    let phase = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let omega_host = Seeded::splitmix64(53).uniform(phase.out_len());
    let up = |values: &[f64]| upload(&budget, 0, stream, values).unwrap();
    let (eps_occ, eps_vir, g) = (up(&x.eps_occ), up(&x.eps_vir), up(&x.g));
    let (mut omega, mut t1, mut t2) = (up(&omega_host), up(&x.t1), up(&x.t2));
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let mut u = budget.device::<f64>(0, o * o * v * v);
    let (mut phi_vv, mut phi_oo) = (
        budget.device::<f64>(0, v * v),
        budget.device::<f64>(0, o * o),
    );
    let mut e = budget.device::<f64>(0, 1);
    for buf in [&mut scratch, &mut u, &mut phi_vv, &mut phi_oo, &mut e] {
        stream.fill(buf, 0xFF).unwrap();
    }

    // u, Φ and the energy at the seeded amplitudes, before the update.
    phase.form_u(&held, &t2, &mut u).unwrap();
    phase
        .phi(&held, &g, &u, &mut phi_vv, &mut phi_oo, &mut scratch)
        .unwrap();
    phase
        .energy(&held, &g, &t1, &t2, &mut e, &mut scratch)
        .unwrap();
    let u_got = download(&budget, 0, stream, &u).unwrap();
    let u_mag: Vec<f64> = (0..o * o * v * v)
        .map(|at| {
            let (ij, ab) = (at / (v * v), at % (v * v));
            2.0 * x.t2[at].abs() + x.t2[ij * v * v + (ab % v) * v + ab / v].abs()
        })
        .collect();
    for at in 0..u_got.len() {
        assert!(
            (u_got[at] - x.u[at]).abs() <= f64::EPSILON * u_mag[at],
            "u at {at}"
        );
    }

    let gi = |k, l, c, d| x.g[at(o, v, k, l, c, d)];
    let ui = |k, l, c, d| x.u[at(o, v, k, l, c, d)];
    let n_phi = (o * o * v + 4) as f64 * f64::EPSILON;
    let phi_vv_got = download(&budget, 0, stream, &phi_vv).unwrap();
    for b in 0..v {
        for c in 0..v {
            let (mut sum, mut mag) = (0.0, 0.0);
            for k in 0..o {
                for l in 0..o {
                    for d in 0..v {
                        // Φ_bc = Σ_kld u_kl^bd (ld|kc), (ld|kc) = g[l, k, d, c].
                        let p = ui(k, l, b, d) * gi(l, k, d, c);
                        sum += p;
                        mag += p.abs();
                    }
                }
            }
            let got = phi_vv_got[c + v * b];
            assert!(
                (got - sum).abs() <= n_phi * mag,
                "Φ_vv ({b}, {c}): {got} against {sum}"
            );
        }
    }
    let phi_oo_got = download(&budget, 0, stream, &phi_oo).unwrap();
    for k in 0..o {
        for j in 0..o {
            let (mut sum, mut mag) = (0.0, 0.0);
            for l in 0..o {
                for c in 0..v {
                    for d in 0..v {
                        // Φ_kj = Σ_lcd u_lj^cd (kd|lc), (kd|lc) = g[k, l, d, c].
                        let p = ui(l, j, c, d) * gi(k, l, d, c);
                        sum += p;
                        mag += p.abs();
                    }
                }
            }
            let got = phi_oo_got[j + o * k];
            assert!(
                (got - sum).abs() <= n_phi * mag,
                "Φ_oo ({k}, {j}): {got} against {sum}"
            );
        }
    }

    let (mut e_ref, mut e_mag) = (0.0, 0.0);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let tau = |a, b| x.t2[at(o, v, i, j, a, b)] + x.t1[a + v * i] * x.t1[b + v * j];
                    let p = tau(a, b) * (2.0 * gi(i, j, a, b) - gi(i, j, b, a));
                    e_ref += p;
                    e_mag += tau(a, b).abs() * (2.0 * gi(i, j, a, b).abs() + gi(i, j, b, a).abs());
                }
            }
        }
    }
    let e_got = download(&budget, 0, stream, &e).unwrap()[0];
    let bar = (o * o * v * v + 8) as f64 * f64::EPSILON * e_mag;
    println!("energy: {e_got:.15} against {e_ref:.15}, bar {bar:.1e}");
    assert!((e_got - e_ref).abs() <= bar, "E {e_got} against {e_ref}");

    phase
        .update(&held, &eps_occ, &eps_vir, &mut omega, &mut t1, &mut t2)
        .unwrap();
    let (dt, t1_got, t2_got) = (
        download(&budget, 0, stream, &omega).unwrap(),
        download(&budget, 0, stream, &t1).unwrap(),
        download(&budget, 0, stream, &t2).unwrap(),
    );
    let base = o * o * v * v;
    let check = |what: &str, at: usize, d: f64, t: f64, got_dt: f64, got_t: f64| {
        let step = omega_host[at] / d;
        assert!(
            (got_dt - step).abs() <= 4.0 * f64::EPSILON * step.abs(),
            "{what} Δt at {at}"
        );
        let bar = 4.0 * f64::EPSILON * (t.abs() + step.abs());
        assert!((got_t - (t + step)).abs() <= bar, "{what} t + Δt at {at}");
    };
    for i in 0..o {
        for a in 0..v {
            let d = x.eps_occ[i] - x.eps_vir[a];
            let k = a + v * i;
            check("t1", base + k, d, x.t1[k], dt[base + k], t1_got[k]);
        }
    }
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let k = at(o, v, i, j, a, b);
                    let d = x.eps_occ[i] + x.eps_occ[j] - x.eps_vir[a] - x.eps_vir[b];
                    check("t2", k, d, x.t2[k], dt[k], t2_got[k]);
                }
            }
        }
    }
}

/// A grant a byte under the least, [`ResidualPhase::bytes`] at widths of
/// one, refused as `InvalidConfig` naming the least's bytes; the least
/// itself accepted at those widths.
#[test]
fn a_grant_a_byte_under_the_least_is_refused() {
    let (q, o, v) = DIMS;
    let least = ResidualPhase::bytes(q, o, v, 1, 1);
    let phase = ResidualPhase::new(q, o, v, least).unwrap();
    assert_eq!((phase.width(), phase.vir_width()), (1, 1));
    let refused = ResidualPhase::new(q, o, v, least - 1).unwrap_err();
    assert_eq!(refused.kind, ErrorKind::InvalidConfig);
    let message = refused.to_string();
    assert!(message.contains(&least.to_string()), "{message}");
    assert!(message.contains(&(least - 1).to_string()), "{message}");
}
