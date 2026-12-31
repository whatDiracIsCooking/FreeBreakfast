//! `fb_mrpt::caspt2::classes_adjoint` on GPU 0 (tier 4; `docs/caspt2.md`,
//! "What a gradient will read"): each class's form Q (the module's "The
//! form") at a small seeded state, dm1 to dm3 those of a seeded CI vector,
//! f_tu, E0^act, the orbital energies and the B blocks seeded, dm4f that
//! vector's over f_tu and F^I seeded, its bases the forward's there and
//! held.
//!
//! - **The bars** (`class_bars_are_the_forms_derivative`): ⟨bar, direction⟩
//!   against the five-point difference of Q along a seeded direction of
//!   each input in turn, dm1, dm2, dm3, dm4f, f_tu (symmetric), E0^act, the
//!   core and the virtual orbital energies, F^I and each B block, over two
//!   seeded pairs on Ĥ and two on Ŝ, no set equal to another, a seeded M_b
//!   and a seeded symmetric bar on S, at the widest batch and at a batch of
//!   one. Q is rebuilt on the host from `class_block`'s S and A, the
//!   class's slabs and one-body rows as sums over B, S₁ out of dm1 and dm2,
//!   and `Paired::to_pm`, over S_± and A_± as direct ± exchange, so neither
//!   the forms' ± factors nor the walk's contraction is the reverse's own.
//!   Q is a polynomial of degree 3 at most in the inputs together, on which
//!   the difference is exact at any step, so the bar is the rounding of
//!   sums of the inputs' own scale: 1e-10 relative. An input a class does
//!   not read has a zero bar and a difference of rounding alone.
//! - **The energy** (`the_form_at_the_amplitudes_is_the_energy`): the same
//!   host Q at the uncoupled amplitudes y = −g, the one Ĥ pair (y, y) and
//!   `M_b = 2 y`, against the class's uncoupled energy, the Hylleraas value
//!   the solve reports, within 1e-12 relative: the same terms reassociated.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::strings::StringSet;
use fb_core::stencil::FIRST_5;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, syevd_lwork};
use fb_mrpt::caspt2::classes::{block_scratch, class_block, class_energy, class_scratch, paired};
use fb_mrpt::caspt2::classes_adjoint::{
    AmplitudePair, Bars, Form, class_adjoint, class_adjoint_scratch,
};
use fb_mrpt::caspt2::{Canonical, Inputs, Refilling, Solved, Space};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::{Counts, MoBlocks};

use crate::caspt2_fixture::{apply, device, ledger, rdms, read};

/// The paired classes.
const PAIRED: [Class; 5] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
];
/// The classes, the paired first.
pub(crate) const CLASSES: [Class; 8] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sr,
    Class::Si,
    Class::Sir,
];
/// A bar against the exact difference, relative.
const BAR: f64 = 1e-10;
/// Q at the amplitudes against the class's energy, relative.
const ENERGY: f64 = 1e-12;
/// The difference's step along a direction of the inputs' own scale.
const STEP: f64 = 0.5;
pub(crate) const COUNTS: Counts = Counts {
    aux: 6,
    core: 2,
    act: 3,
    virt: 3,
};
const FROZEN: usize = 1;
pub(crate) const N_MO: usize = FROZEN + COUNTS.core + COUNTS.act + COUNTS.virt;

/// Every input Q reads, or a direction or a bar of each, in this order:
/// dm1, dm2, dm3, f_tu, E0^act, the correlated core's and the virtuals'
/// orbital energies, B_aa, B_ca, B_va, B_cv and B_vc, dm4f and F^I.
pub(crate) type Point = [Vec<f64>; 14];
const NAMES: [&str; 14] = [
    "dm1", "dm2", "dm3", "f_tu", "E0^act", "e_core", "e_virt", "B_aa", "B_ca", "B_va", "B_cv",
    "B_vc", "dm4f", "F^I",
];

/// The seeded state, its orbital energies apart enough that no
/// denominator is near zero.
pub(crate) fn point(seeded: &mut Seeded) -> Point {
    let n = COUNTS.act;
    let mut ci = seeded.uniform(9);
    let norm = ci.iter().map(|c| c * c).sum::<f64>().sqrt();
    ci.iter_mut().for_each(|c| *c /= norm);
    let [dm1, dm2, dm3] = rdms(n, (2, 1), &ci);
    let f = seeded.symmetric(n);
    let dm4f = dm4f(n, &ci, &f);
    let e0 = f.iter().zip(&dm1).map(|(f, d)| f * d).sum();
    let mut apart = |len: usize, at: f64| {
        let x = seeded.uniform(len);
        x.iter().map(|x| at + x).collect::<Vec<f64>>()
    };
    let (e_core, e_virt) = (apart(COUNTS.core, -8.0), apart(COUNTS.virt, 8.0));
    let lens = COUNTS.lens();
    let [aa, ca, va, cv] = [lens.aa, lens.ca, lens.va, lens.cv].map(|len| seeded.uniform(len));
    let (nc, nv, na) = (COUNTS.core, COUNTS.virt, COUNTS.aux);
    let vc = (0..lens.vc)
        .map(|k| {
            let (r, i, q) = (k / (nc * na), (k / na) % nc, k % na);
            cv[(i * nv + r) * na + q]
        })
        .collect();
    [
        dm1,
        dm2,
        dm3,
        f,
        vec![e0],
        e_core,
        e_virt,
        aa,
        ca,
        va,
        cv,
        vc,
        dm4f,
        seeded.symmetric(N_MO),
    ]
}

/// dm4f = ⟨c|E_pq E_rs E_tu F|c⟩ of `ci` at (2, 1) electrons over `n`
/// orbitals and f_tu, row-major.
pub(crate) fn dm4f(n: usize, ci: &[f64], f: &[f64]) -> Vec<f64> {
    let sets = [2, 1].map(|k| StringSet::new(n, k).unwrap());
    let on = |k: usize, v: &[f64]| apply(n, (&sets[0], &sets[1]), (k / n, k % n), v);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let mut fc = vec![0.0; ci.len()];
    for (k, f) in f.iter().enumerate() {
        fc.iter_mut()
            .zip(on(k, ci))
            .for_each(|(to, x)| *to += f * x);
    }
    let n2 = n * n;
    let bra: Vec<_> = (0..n2).map(|k| on((k % n) * n + k / n, ci)).collect();
    let one: Vec<_> = (0..n2).map(|k| on(k, &fc)).collect();
    let two: Vec<_> = (0..n2 * n2).map(|k| on(k / n2, &one[k % n2])).collect();
    (0..n2.pow(3))
        .map(|k| dot(&bra[k / (n2 * n2)], &two[k % (n2 * n2)]))
        .collect()
}

/// `at` moved by `step` along `along`'s input `k`.
fn moved(at: &Point, along: &Point, k: usize, step: f64) -> Point {
    let mut out = at.clone();
    for (x, d) in out[k].iter_mut().zip(&along[k]) {
        *x += step * d;
    }
    out
}

/// A point's arrays on GPU 0 and its host half.
pub(crate) struct OnCard {
    arrays: [DeviceBuf<f64>; 10],
    /// f, `n_mo²`, its active block f_tu and the rest, which no
    /// class reads, zero.
    fock: DeviceBuf<f64>,
    canonical: Canonical,
    e0: f64,
}

impl OnCard {
    pub(crate) fn new(budget: &Budget<'_>, gpu: &GpuResources, p: &Point) -> Self {
        let up = |k: usize| device(budget, gpu.stream(), &p[k]);
        let e_core = [vec![-20.0; FROZEN], p[5].clone()].concat();
        let (n, at) = (COUNTS.act, FROZEN + COUNTS.core);
        let mut fock = [0.0; N_MO * N_MO];
        for (k, f) in p[3].iter().enumerate() {
            fock[(at + k / n) * N_MO + at + k % n] = *f;
        }
        // E0 = E0^act + 2 Σ ε over the whole core.
        let e0 = p[4][0] + 2.0 * e_core.iter().sum::<f64>();
        Self {
            arrays: [0, 1, 2, 7, 8, 9, 10, 11, 12, 13].map(up),
            fock: device(budget, gpu.stream(), &fock),
            canonical: Canonical {
                e_core,
                f_act: p[3].clone(),
                e_virt: p[6].clone(),
            },
            e0,
        }
    }

    pub(crate) fn inputs(&self) -> Inputs<'_> {
        let [dm1, dm2, dm3, aa, ca, va, cv, vc, dm4f, inactive] =
            self.arrays.each_ref().map(|d| part(d, 0, d.len()));
        Inputs {
            space: Space {
                counts: COUNTS,
                frozen: FROZEN,
            },
            blocks: MoBlocks { aa, ca, va, cv, vc },
            fock: part(&self.fock, 0, N_MO * N_MO),
            canonical: &self.canonical,
            inactive,
            e0: self.e0,
            dm1,
            dm2,
            dm3,
            dm4f: Some(dm4f),
            ras: None,
            refilling: Refilling::default(),
        }
    }
}

/// `class`'s basis size.
fn basis(class: Class) -> usize {
    let n = COUNTS.act;
    match class {
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sr | Class::Si => n.pow(3),
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    }
}

/// `class`'s bases at `inputs`, as a solve reports them, and its uncoupled
/// amplitudes −g.
pub(crate) fn solved(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> (Solved, Vec<f64>) {
    let lwork = syevd_lwork(1..=basis(class), |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &COUNTS, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (pc, paired) = if PAIRED.contains(&class) {
        let (pc, pm) = paired(
            gpu,
            class,
            inputs,
            Batch::Budget,
            0.0,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap_or_else(|e| panic!("{class:?}: {e}"));
        (pc, Some(pm))
    } else {
        let pc = class_energy(
            gpu,
            class,
            inputs,
            Batch::Budget,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap_or_else(|e| panic!("{class:?}: {e}"));
        (pc, None)
    };
    let g = (paired.as_ref()).map_or(pc.g, |pm| pm.g.concat());
    let at = Solved {
        class,
        at: 0,
        len: g.len(),
        u: pc.u,
        uncoupled: pc.energy,
        corrected: pc.energy,
        contribution: pc.energy,
        paired,
    };
    (at, g.iter().map(|g| -g).collect())
}

/// `class_block`'s S and A of `class`, row-major `d × d`, each
/// symmetrized.
fn blocks(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> [Vec<f64>; 2] {
    let d = basis(class);
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let mut work = budget.device::<f64>(0, block_scratch(class, &COUNTS).unwrap());
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    [s, a].map(|x| {
        let x = read(budget, gpu.stream(), &x);
        (0..d * d)
            .map(|k| 0.5 * (x[k] + x[(k % d) * d + k / d]))
            .collect()
    })
}

/// `X_d ± X_x` of a paired class's S or A: Sijr's and Srsi's 2 X ∓ X,
/// Srs's and Sij's X ± X P, P the swap of its column pair; X itself of a
/// class with no ± blocks.
fn plus_minus(class: Class, x: &[f64], sign: f64) -> Vec<f64> {
    let (n, d) = (COUNTS.act, basis(class));
    (0..x.len())
        .map(|k| match class {
            Class::Sijr | Class::Srsi => (2.0 - sign) * x[k],
            Class::Sr | Class::Si | Class::Sir => x[k],
            _ => {
                let (row, col) = (k / d, k % d);
                x[k] + sign * x[row * d + (col % n) * n + col / n]
            }
        })
        .collect()
}

/// `(xa|yb) = Σ_Q X[x][a][Q] Y[y][b][Q]`, the blocks' second extents
/// `na` and `nb`.
fn eri(x: &[f64], [p, a, na]: [usize; 3], y: &[f64], [q, b, nb]: [usize; 3]) -> f64 {
    let naux = COUNTS.aux;
    let x = &x[(p * na + a) * naux..][..naux];
    let y = &y[(q * nb + b) * naux..][..naux];
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// PC's per-tuple covariant right-hand side `⟨Ω_t U|H|0⟩` (`classes`'
/// "The right-hand side"), `m` a tuple in PC's order, over the host's
/// slab sums, the one-body rows, the symmetrized S and S₁.
fn rhs(class: Class, p: &Point, s: &[f64], u: &[f64]) -> Vec<f64> {
    let (nc, n, nv) = (COUNTS.core, COUNTS.act, COUNTS.virt);
    let [.., aa, ca, va, cv, vc, _, _] = p;
    if class == Class::Sijrs {
        let at = |i, r, j, s| eri(cv, [i, r, nv], cv, [j, s, nv]);
        return (0..nc * nv * nc * nv)
            .map(|t| {
                let (i, r, j, s) = (
                    t / (nv * nc * nv),
                    (t / (nc * nv)) % nv,
                    (t / nv) % nc,
                    t % nv,
                );
                4.0 * at(i, r, j, s) - 2.0 * at(i, s, j, r)
            })
            .collect();
    }
    // Each tuple's row over the class's functions, S's labels.
    let row = |t: usize, l: usize| -> f64 {
        match class {
            Class::Sijr => {
                let (r, i, j) = (t / (nc * nc), (t / nc) % nc, t % nc);
                // (rj|ip) at y[r, j, i]: the row's own i is y's second.
                let x = |j, i| eri(vc, [r, j, nc], ca, [i, l, n]);
                2.0 * x(i, j) - x(j, i)
            }
            Class::Srsi => {
                let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
                let x = |r, s| eri(vc, [r, i, nc], va, [s, l, n]);
                2.0 * x(r, s) - x(s, r)
            }
            Class::Srs => {
                let (r, s) = (t / nv, t % nv);
                let (p, q) = (l / n, l % n);
                eri(va, [s, q, n], va, [r, p, n])
            }
            Class::Sr => eri(va, [t, (l / n) % n, n], aa, [l / (n * n), l % n, n]),
            Class::Si => eri(ca, [t, (l / n) % n, n], aa, [l / (n * n), l % n, n]),
            Class::Sir => {
                let (r, i, p, q) = (t / nc, t % nc, (l / n) % n, l % n);
                if l < n * n {
                    eri(vc, [r, i, nc], aa, [p, q, n])
                } else {
                    eri(va, [r, q, n], ca, [i, p, n])
                }
            }
            _ => {
                let (i, j) = (t / nc, t % nc);
                let (p, q) = (l / n, l % n);
                eri(ca, [j, q, n], ca, [i, p, n])
            }
        }
    };
    let d = basis(class);
    let m = u.len() / d;
    let su: Vec<f64> = (0..d * m)
        .map(|k| {
            (0..d)
                .map(|l| s[(k / m) * d + l] * u[(k % m) * d + l])
                .sum()
        })
        .collect();
    let tuples = match class {
        Class::Sijr => nv * nc * nc,
        Class::Srsi => nv * nv * nc,
        Class::Srs => nv * nv,
        Class::Sr => nv,
        Class::Si => nc,
        Class::Sir => nv * nc,
        _ => nc * nc,
    };
    let h1 = one_body(class, p, u);
    (0..tuples * m)
        .map(|k| {
            let own: f64 = (0..d).map(|l| row(k / m, l) * su[l * m + k % m]).sum();
            own + h1.get(k).unwrap_or(&0.0)
        })
        .collect()
}

/// The one-body rows' share of [`rhs`], `(S₁ U)ᵀ h1_t`, of Sr, Si and Sir;
/// empty for the rest. S₁ is ⟨Ω† E_ra⟩'s, ⟨Ω† E_ai⟩'s or ⟨Ω† E_ri⟩'s.
fn one_body(class: Class, p: &Point, u: &[f64]) -> Vec<f64> {
    let (nc, n, nv) = (COUNTS.core, COUNTS.act, COUNTS.virt);
    let [dm1, dm2, .., aa, _, va, _, _, _, fi] = p;
    let d = basis(class);
    let tuples = match class {
        Class::Sr => nv,
        Class::Si => nc,
        Class::Sir => nv * nc,
        _ => return vec![],
    };
    let m = u.len() / d;
    // S₁, d × n1, and each tuple's one-body row over n1.
    let delta = |a: usize, b: usize| f64::from(u8::from(a == b));
    let (n1, s1): (usize, Vec<f64>) = match class {
        Class::Sr | Class::Si => {
            let at = |[a, b, c, d]: [usize; 4]| ((a * n + b) * n + c) * n + d;
            let of = |k: usize| {
                let (p, q, r, a) = (k / n.pow(3), (k / (n * n)) % n, (k / n) % n, k % n);
                if class == Class::Sr {
                    dm2[at([r, p, q, a])]
                } else {
                    2.0 * dm1[r * n + p] * delta(q, a) - dm2[at([r, p, a, q])]
                }
            };
            (n, (0..d * n).map(of).collect())
        }
        _ => {
            let of = |k: usize| {
                let scale = if k < n * n { 2.0 } else { -1.0 };
                scale * dm1[(k % n) * n + (k / n) % n]
            };
            (1, (0..d).map(of).collect())
        }
    };
    let (i0, a0, r0) = (FROZEN, FROZEN + nc, FROZEN + nc + n);
    let one = |t: usize, a: usize| -> f64 {
        match class {
            Class::Sr => {
                let exchange: f64 = (0..n).map(|b| eri(va, [t, b, n], aa, [b, a, n])).sum();
                fi[(a0 + a) * N_MO + r0 + t] - exchange
            }
            Class::Si => fi[(i0 + t) * N_MO + a0 + a],
            _ => fi[(i0 + t % nc) * N_MO + r0 + t / nc],
        }
    };
    let s1u: Vec<f64> = (0..n1 * m)
        .map(|k| {
            (0..d)
                .map(|l| s1[l * n1 + k / m] * u[(k % m) * d + l])
                .sum()
        })
        .collect();
    (0..tuples * m)
        .map(|k| {
            let (t, k) = (k / m, k % m);
            (0..n1).map(|a| one(t, a) * s1u[a * m + k]).sum::<f64>()
        })
        .collect()
}

/// Δ of `class`'s tuples, of a paired one's pairs of ± block `b`, in the module's order: the pairs
/// `i ≤ j` (`<` in the − block) of the exchanged label, Sijr's under each
/// r and Srsi's over each i, Sijrs's core pairs over its virtual ones.
fn deltas(class: Class, b: usize, ec: &[f64], ev: &[f64]) -> Vec<f64> {
    let pairs = |e: &[f64]| -> Vec<f64> {
        let mut out = vec![];
        for i in 0..e.len() {
            for j in i + b..e.len() {
                out.push(e[i] + e[j]);
            }
        }
        out
    };
    let (cc, vv) = (pairs(ec), pairs(ev));
    let over = |outer: &[f64], inner: &[f64], sign: [f64; 2]| -> Vec<f64> {
        (outer.iter())
            .flat_map(|o| inner.iter().map(move |i| sign[0] * o + sign[1] * i))
            .collect()
    };
    match class {
        Class::Sijr => over(ev, &cc, [1.0, -1.0]),
        Class::Srsi => over(&vv, ec, [1.0, -1.0]),
        Class::Srs => vv,
        Class::Sij => cc.iter().map(|e| -e).collect(),
        Class::Sr => ev.to_vec(),
        Class::Si => ec.iter().map(|e| -e).collect(),
        Class::Sir => over(ev, ec, [1.0, -1.0]),
        _ => over(&cc, &vv, [-1.0, 1.0]),
    }
}

/// The form's amplitudes, on the host: each pair its left and right.
struct Seeds {
    fock: Vec<[Vec<f64>; 2]>,
    metric: Vec<[Vec<f64>; 2]>,
    linear: Vec<f64>,
    /// `d × d`, symmetric.
    metric_bar: Vec<f64>,
}

/// `pairs` as [`Form`] borrows them.
fn borrowed(pairs: &[[Vec<f64>; 2]]) -> Vec<AmplitudePair<'_>> {
    (pairs.iter())
        .map(|[left, right]| AmplitudePair { left, right })
        .collect()
}

/// Q at the point `p`, the bases `at` held (the module's "The form"), from
/// `class_block` and the host's right-hand side.
fn form(budget: &Budget<'_>, gpu: &GpuResources, p: &Point, at: &Solved, x: &Seeds) -> f64 {
    let class = at.class;
    let card = OnCard::new(budget, gpu, p);
    let d = basis(class);
    let [s, a] = if class == Class::Sijrs {
        [vec![], vec![]]
    } else {
        blocks(budget, gpu, class, &card.inputs())
    };
    let b = rhs(class, p, &s, &at.u);
    // Each block's U, its modes and its V.
    let (us, b): ([&[f64]; 2], [Vec<f64>; 2]) = match &at.paired {
        Some(pm) => (pm.u.each_ref().map(Vec::as_slice), pm.to_pm(&b)),
        None => ([&at.u, &[]], [b, vec![]]),
    };
    let modes = match &at.paired {
        Some(pm) => pm.lambda.each_ref().map(Vec::len),
        None => [at.u.len() / d, 0],
    };
    let mut q: f64 = x.metric_bar.iter().zip(&s).map(|(y, s)| y * s).sum();
    let mut k0 = 0;
    for (block, sign) in [(0, 1.0), (1, -1.0)] {
        let m = modes[block];
        if m == 0 {
            continue;
        }
        let sandwich = |x: &[f64]| -> Vec<f64> {
            if class == Class::Sijrs {
                return vec![1.0];
            }
            let x = plus_minus(class, x, sign);
            let u = |i: usize, k: usize| us[block][k * d + i];
            (0..m * m)
                .map(|kl| {
                    (0..d * d)
                        .map(|ij| u(ij / d, kl / m) * x[ij] * u(ij % d, kl % m))
                        .sum()
                })
                .collect()
        };
        let s = sandwich(&s);
        let a = if class == Class::Sijrs {
            vec![0.0]
        } else {
            sandwich(&a)
        };
        let deltas = deltas(class, block, &p[5], &p[6]);
        assert_eq!(deltas.len() * m, b[block].len(), "{class:?}'s ± pairs");
        for (pair, delta) in deltas.iter().enumerate() {
            let own = k0 + pair * m..k0 + (pair + 1) * m;
            let mut between = |pairs: &[[Vec<f64>; 2]], x: &dyn Fn(usize) -> f64| {
                for [l, t] in pairs {
                    let (l, t) = (&l[own.clone()], &t[own.clone()]);
                    q += (0..m * m)
                        .map(|kj| l[kj / m] * x(kj) * t[kj % m])
                        .sum::<f64>();
                }
            };
            between(&x.fock, &|kj| a[kj] + delta * s[kj]);
            between(&x.metric, &|kj| s[kj]);
            let v = &b[block][pair * m..(pair + 1) * m];
            q += x.linear[own].iter().zip(v).map(|(m, v)| m * v).sum::<f64>();
        }
        k0 += b[block].len();
    }
    q
}

/// `class_adjoint`'s bars at `p`, dm2f's and dm3f's closed onto dm2, dm3
/// and f_tu, in [`Point`]'s order.
fn bars(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    p: &Point,
    form: &Form<'_>,
    batch: Batch,
) -> Point {
    let (stream, n) = (gpu.stream(), COUNTS.act);
    let card = OnCard::new(budget, gpu, p);
    let class = form.basis.class;
    let (len, pinned) = class_adjoint_scratch(class, &COUNTS, batch).unwrap();
    let mut work = budget.device::<f64>(0, len);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let zeros = |len: usize| device(budget, stream, &vec![0.0; len]);
    let mut rdm = [2, 4, 6, 2, 4, 6, 2].map(|k| zeros(n.pow(k)));
    let mut inactive = zeros(N_MO * N_MO);
    let lens = COUNTS.lens();
    let mut slabs = MoBlocks {
        aa: zeros(lens.aa),
        ca: zeros(lens.ca),
        va: zeros(lens.va),
        cv: zeros(lens.cv),
        vc: zeros(lens.vc),
    };
    let mut e0 = 0.0;
    let (mut e_core, mut e_virt) = (vec![0.0; COUNTS.core], vec![0.0; COUNTS.virt]);
    let [dm1, dm2, dm3, dm2f, dm3f, dm4f, f_act] = rdm.each_mut().map(|d| {
        let len = d.len();
        part_mut(d, 0, len)
    });
    let mut onto = Bars {
        dm1,
        dm2,
        dm3,
        dm2f,
        dm3f,
        dm4f,
        f_act,
        inactive: part_mut(&mut inactive, 0, N_MO * N_MO),
        e0_act: &mut e0,
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    class_adjoint(
        gpu,
        &card.inputs(),
        form,
        &mut onto,
        &mut slabs,
        &mut host,
        &mut work,
    )
    .unwrap_or_else(|e| panic!("{class:?}: {e}"));
    let [dm1, mut dm2, mut dm3, dm2f, dm3f, dm4f, mut f] = rdm.map(|d| read(budget, stream, &d));
    // dm2f = dm2 · f and dm3f = dm3 · f, over the last pair.
    for (bar, dm, onto) in [(&dm2f, &p[1], &mut dm2), (&dm3f, &p[2], &mut dm3)] {
        for (k, onto) in onto.iter_mut().enumerate() {
            *onto += bar[k / (n * n)] * p[3][k % (n * n)];
            f[k % (n * n)] += bar[k / (n * n)] * dm[k];
        }
    }
    let [aa, ca, va, cv, vc] =
        [slabs.aa, slabs.ca, slabs.va, slabs.cv, slabs.vc].map(|d| read(budget, stream, &d));
    [
        dm1,
        dm2,
        dm3,
        f,
        vec![e0],
        e_core,
        e_virt,
        aa,
        ca,
        va,
        cv,
        vc,
        dm4f,
        read(budget, stream, &inactive),
    ]
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn class_bars_are_the_forms_derivative() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seeded = Seeded::splitmix64(7242);
    let p = point(&mut seeded);
    let mut along: Point = p.each_ref().map(|x| seeded.uniform(x.len()));
    along[3] = seeded.symmetric(COUNTS.act);
    for class in CLASSES {
        let card = OnCard::new(&budget, &gpu, &p);
        let (at, _) = solved(&budget, &gpu, class, &card.inputs());
        assert!(at.len > 0, "{class:?}");
        let x = Seeds {
            fock: (0..2)
                .map(|_| [0; 2].map(|_| seeded.uniform(at.len)))
                .collect(),
            metric: (0..2)
                .map(|_| [0; 2].map(|_| seeded.uniform(at.len)))
                .collect(),
            linear: seeded.uniform(at.len),
            metric_bar: seeded.symmetric(basis(class)),
        };
        let (fock, metric) = (borrowed(&x.fock), borrowed(&x.metric));
        let metric_bar = device(&budget, gpu.stream(), &x.metric_bar);
        let of = Form {
            basis: &at,
            fock: &fock,
            metric: &metric,
            linear: &x.linear,
            metric_bar: (class != Class::Sijrs).then(|| part(&metric_bar, 0, x.metric_bar.len())),
        };
        let got = [Batch::Width(0), Batch::Budget].map(|b| bars(&budget, &gpu, &p, &of, b));
        let between: f64 = (x.fock.iter())
            .flat_map(|[l, t]| l.iter().zip(t).map(|(l, t)| l * t))
            .sum();
        println!(
            "{class:?}: E0^act's bar {} beside −Σ L·T {}",
            got[0][4][0], -between
        );
        let base = form(&budget, &gpu, &p, &at, &x).abs();
        for (k, name) in NAMES.iter().enumerate() {
            let want = FIRST_5.accumulate(STEP, |s| {
                let p = moved(&p, &along, k, f64::from(s) * STEP);
                [form(&budget, &gpu, &p, &at, &x)]
            })[0];
            for (got, batch) in got.iter().zip(["the widest batch", "a batch of one"]) {
                let inner: f64 = got[k].iter().zip(&along[k]).map(|(b, d)| b * d).sum();
                let read = got[k].iter().any(|b| *b != 0.0);
                let scale = if read { want.abs() } else { base };
                let miss = (inner - want).abs() / scale;
                println!("{class:?} {name} at {batch}: {inner:e} against {want:e}, {miss:e}");
                assert!(
                    miss <= BAR,
                    "{class:?}: {name}'s bar at {batch}, {inner} along the direction, off the \
                     difference {want} by {miss:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_form_at_the_amplitudes_is_the_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let p = point(&mut Seeded::splitmix64(7242));
    let card = OnCard::new(&budget, &gpu, &p);
    for class in CLASSES {
        let (at, y) = solved(&budget, &gpu, class, &card.inputs());
        let x = Seeds {
            linear: y.iter().map(|y| 2.0 * y).collect(),
            fock: vec![[y.clone(), y]],
            metric: vec![],
            metric_bar: vec![],
        };
        let got = form(&budget, &gpu, &p, &at, &x);
        let miss = ((got - at.uncoupled) / at.uncoupled).abs();
        println!("{class:?}: {got} against {}, {miss:e}", at.uncoupled);
        assert!(
            miss <= ENERGY,
            "{class:?}: Q {got} off the energy {} by {miss:e}",
            at.uncoupled
        );
    }
}
