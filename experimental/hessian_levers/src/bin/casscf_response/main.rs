//! The CASSCF Hessian's CP columns solved over an explicit orbital Hessian
//! (#7858, `casscf_response.md`).
//!
//! `casscf_response [--scratch <dir>]`: water's CAS(4,4) at one root and at
//! two averages. `casscf_response --decapentaene <1|2> [--scratch <dir>]`:
//! decapentaene's CAS(6,6) at one root or an even average of two. Each case
//! converges through `fb-steps`, which also writes the columns' right-hand
//! sides, then solves them by today's products and over the matrix, on one
//! state in one process. Exits 1 past a bar. `casscf_response --counts`:
//! the formulas alone, with no card.
//!
//! **Today's code, compiled here.** `relaxed_hessian`, `zvector` and
//! `orbital_pairs` are links to `mcscf/gpu/src`'s own files: the CI's
//! response and the block solve are private to `fb-mcscf` around its
//! concrete `Hessian`, and here `crate::hessian::Hessian` is this binary's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod explicit;
mod hessian;
#[allow(
    dead_code,
    unused_imports,
    reason = "fb-mcscf's file, of which the CP solve is used"
)]
mod orbital_pairs;
#[allow(
    dead_code,
    unused_imports,
    reason = "fb-mcscf's file, of which the CP solve is used"
)]
mod relaxed_hessian;
mod step;
#[allow(
    dead_code,
    unused_imports,
    reason = "fb-mcscf's file, of which the CP solve is used"
)]
mod zvector;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::max_abs;
use fb_core_gpu::device::{OP_N, OP_T};
use fb_hessian_levers::{
    Fit, Row, Spec, converge, provenance, repository, scratch_directory, table,
};
use fb_mcscf::{dynamic_weights, home};

use explicit::{Sizes, Trapezoids};
use step::{Measured, State, TOLERANCE, measure};

/// The orbital product against today's, of today's largest element.
const BAR: f64 = 1e-12;

/// What `zvector` takes of `fb_mcscf::dynamic_response`, whose `woodbury` is
/// private: no case here has dynamic weights.
mod dynamic_response {
    use fb_core::error_handling::{Error, Result};

    pub fn woodbury(
        _: (&[f64], &[f64]),
        _: f64,
        _: &[f64],
        _: (&mut [f64], &mut [f64]),
        _: &mut [f64],
    ) -> Result<()> {
        Err(Error::unsupported("this prototype takes fixed weights"))
    }
}

/// `fb_mcscf::third_derivative::Rotations`, whose `pairs` is private,
/// copied at b4fa3573e.
mod third_derivative {
    use crate::zvector::rotating_pairs;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[allow(dead_code, reason = "the CP solve's Θ are the unequal pairs'")]
    pub enum Rotations {
        Unequal,
        Every,
    }

    impl Rotations {
        pub(crate) fn pairs(self, weights: &[f64]) -> impl Iterator<Item = bool> + '_ {
            let every = self == Self::Every;
            rotating_pairs(weights).map(move |rotates| rotates || every)
        }

        pub fn slots(self, weights: &[f64]) -> usize {
            self.pairs(weights).filter(|&p| p).count()
        }
    }
}

fn as_i32(x: usize) -> Result<i32> {
    i32::try_from(x).map_err(|_| Error::unsupported(format!("an extent of {x} is past BLAS's i32")))
}

fn as_i64(x: usize) -> Result<i64> {
    i64::try_from(x).map_err(|_| Error::unsupported(format!("a stride of {x} is past BLAS's i64")))
}

/// `len` doubles in [−1, 1) by splitmix64, `fb_core::testing::Seeded`'s
/// recurrence, which a build without its test feature does not have.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// `spec` converged with its Hessian's right-hand sides written, and its
/// state for products of `k` columns, every column with none.
fn state(mut spec: Spec, k: Option<usize>, triangle: bool, scratch: &Path) -> Result<Arc<State>> {
    spec.tables += "\n[hessian]\n\n[df_hessian]\nwrite = true\n";
    let reference = converge(&spec, scratch)?;
    println!("{}: today's run, {:.1} s", spec.name, reference.seconds);
    let active = (reference.active.as_ref()).ok_or_else(|| Error::config("no CASSCF ran"))?;
    let fit = Fit::new(&reference);
    let s = Sizes {
        m: active.c.len() / reference.n_ao,
        nc: active.n_core,
        a: active.n_act,
        q: fit.dims.n_aux,
    };
    let orbital = reference.array("casscf_rhs_orbital.npy")?;
    let ci = reference.array("casscf_rhs_ci.npy")?;
    let columns = orbital.len() / s.pairs();
    let rotating = zvector::rotating_pairs(&active.weights)
        .filter(|&r| r)
        .count();
    let theta = match rotating {
        0 => Vec::new(),
        _ => reference.array("casscf_rhs_theta.npy")?,
    };
    if orbital.len() != columns * s.pairs()
        || ci.len() != columns * active.ci.len()
        || theta.len() != columns * rotating
    {
        return Err(Error::numerical(format!(
            "the right-hand sides hold {}, {} and {} doubles over {columns} columns",
            orbital.len(),
            ci.len(),
            theta.len()
        )));
    }
    Ok(Arc::new(State {
        s,
        sets: (
            StringSet::new(active.n_act, active.electrons.0)?,
            StringSet::new(active.n_act, active.electrons.1)?,
        ),
        c: active.c.clone(),
        h: reference.core_hamiltonian(),
        e_nuc: reference.nuclear_repulsion(),
        ci: active.ci.clone(),
        energies: active.energies.clone(),
        weights: active.weights.clone(),
        rhs: [orbital, ci, theta],
        k: k.unwrap_or(columns).min(columns),
        triangle,
        fit,
    }))
}

/// The case's rows and its checks' lines; whether every bar held.
fn report(case: &str, s: &State, made: &Measured, rows: &mut Vec<Row>) -> bool {
    let n_ao = s.fit.dims.n_ao;
    let n = s.s.pairs() as f64;
    let [b, two, one, down] = made.build;
    println!(
        "{case}: {} pairs, {} columns in blocks of {}\n  H: asymmetry {:.1e}, its diagonal \
         against today's {:.1e}, against the public triangle's {}\n  build: B's blocks {b:.3} s, \
         the two-electron part {two:.3} s, the one-index terms {one:.3} s, the trapezoids down \
         {down:.3} s; today's H_act and diagonal {:.3} s",
        s.s.pairs(),
        s.columns(),
        s.k,
        made.asymmetry,
        made.diagonal,
        made.triangle
            .map_or("not asked".into(), |e| format!("{e:.1e}")),
        made.today_build,
    );
    let today = made.solves[0].seconds;
    let ways = ["today", "on the card", "on the host"];
    let mut good = made.triangle.is_none_or(|e| e <= BAR);
    for (w, way) in ways.iter().enumerate() {
        let (p, v) = (&made.products[w], &made.solves[w]);
        println!(
            "  {way}: a block's product {:.4} s, off {:.1e}; the solve {:.3} s, its orbital \
             products {:.3} s, {} block products over {} columns, the CP columns' {}; residual \
             {:.2e}, by today's operator {:.2e} with {} more products; Λ off {:.1e}",
            p.seconds,
            p.error,
            v.seconds,
            v.orbital,
            v.products,
            v.columns,
            v.counted,
            v.residual,
            v.cross.0,
            v.cross.1,
            v.off
        );
        good &= p.error <= BAR && v.residual <= TOLERANCE && v.cross.0 <= TOLERANCE;
        let columns = v.columns as f64;
        let (device, host, flops, build) = match w {
            0 => (made.today, 0, columns * s.s.today_flops(n_ao), 0.0),
            1 => ((made.square, made.scratch), 0, columns * 2.0 * n * n, 1.0),
            _ => (
                (32 << 20, made.scratch + made.square),
                made.host,
                columns * 2.0 * n * n,
                1.0,
            ),
        };
        let built = build * (b + two + one + if w == 2 { down } else { 0.0 });
        rows.push(Row {
            case: case.into(),
            variant: (*way).into(),
            device,
            host,
            counts: vec![
                ("CP products", v.counted as f64),
                ("blocks", v.products as f64),
                (
                    "build flops",
                    build * (s.s.build_flops() + s.s.transform_flops(n_ao)),
                ),
                ("product flops", flops),
                (
                    "streamed bytes",
                    if w == 2 {
                        (v.products as u64 * host) as f64
                    } else {
                        0.0
                    },
                ),
                ("build s", (built * 1e3).round() / 1e3),
            ],
            seconds: v.seconds + built,
            error: (w > 0).then_some(p.error),
        });
    }
    println!(
        "  with the build, today's solve over the matrix's: {:.1} on the card",
        today / (made.solves[1].seconds + b + two + one)
    );
    good
}

/// Water's CAS(4,4), at one root and at two averages of two, one OH bond
/// stretched there.
fn water(scratch: &Path) -> Result<bool> {
    let mut rows = Vec::new();
    let mut good = true;
    for (case, name, average) in [
        ("H₂O CAS(4,4), one root", "one", ""),
        (
            "stretched H₂O CAS(4,4), two roots, even",
            "even",
            "nroots = 2\n",
        ),
        (
            "stretched H₂O CAS(4,4), two roots at 0.7 and 0.3",
            "uneven",
            "nroots = 2\nweights = [0.7, 0.3]\n",
        ),
    ] {
        let spec = match average {
            "" => Spec::casscf(),
            // `examples/casscf_sa_hessian.toml`'s: averaged, the single
            // root's orbitals reach a saddle, which the CP solve refuses.
            _ => Spec::new(
                &format!("water_{name}"),
                repository().join("examples/water_cs.xyz"),
                &format!("[casscf]\nncas = 4\nnelecas = 4\n{average}conv_tol_grad = 1e-8\n"),
            ),
        };
        let s = state(spec, None, true, scratch)?;
        good &= report(case, &s, &measure(&s)?, &mut rows);
    }
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(good)
}

/// `baseline.md`'s two cases, but for the Schwarz screen, off here: every
/// column a block at one root and 31 at two, as today's run takes them.
fn decapentaene(roots: usize, scratch: &Path) -> Result<bool> {
    let spec = Spec::new(
        &format!("decapentaene_{roots}"),
        repository().join("tests/data/decapentaene.xyz"),
        &format!(
            "[casscf]\nncas = 6\nnelecas = 6\nactive = [33, 34, 35, 36, 37, 42]\nnroots = \
             {roots}\nconv_tol_grad = 1e-8\n"
        ),
    );
    let s = state(spec, (roots > 1).then_some(31), false, scratch)?;
    let mut rows = Vec::new();
    let case = format!("decapentaene CAS(6,6), {roots} root(s)");
    let good = report(&case, &s, &measure(&s)?, &mut rows);
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(good)
}

/// Bytes and flops by the formulas.
fn counts() {
    for (case, n_ao, columns, s) in [
        (
            "decapentaene CAS(6,6)",
            200,
            69,
            Sizes {
                m: 200,
                nc: 33,
                a: 6,
                q: 976,
            },
        ),
        (
            "L-RSB CAS(12,12)",
            530,
            186,
            Sizes {
                m: 530,
                nc: 87,
                a: 12,
                q: 2578,
            },
        ),
    ] {
        let n = s.pairs() as f64;
        let build = s.build_flops() + s.transform_flops(n_ao);
        let (today, explicit) = (s.today_flops(n_ao), 2.0 * n * n);
        println!(
            "{case}: {} pairs; the square {:.3e} B, its triangle {:.3e} B, trapezoids of 32 MiB \
             {:.3e} B; B's two blocks {:.3e} B and the build's scratch {:.3e} B; build {build:.3e} \
             flops, a column {today:.3e} today and {explicit:.3e} over the matrix, {:.1} fewer; \
             the build is {:.1} of today's columns, {:.2} products of the block of {columns}",
            s.pairs(),
            8.0 * n * n,
            4.0 * n * (n + 1.0),
            8.0 * Trapezoids::within(s.pairs(), 32 << 20).len() as f64,
            8.0 * (s.q * (s.m * s.occ() + s.rot().pow(2))) as f64,
            8.0 * explicit::scratch_lens(&s).iter().sum::<usize>() as f64,
            today / explicit,
            build / (today - explicit),
            build / (today - explicit) / f64::from(columns),
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut args = args.iter().map(String::as_str);
    let (mut roots, mut scratch) = (None, None);
    while let Some(arg) = args.next() {
        match (arg, args.next()) {
            ("--counts", None) => return counts(),
            ("--decapentaene", Some(r @ ("1" | "2"))) => roots = r.parse().ok(),
            ("--scratch", Some(dir)) => scratch = Some(PathBuf::from(dir)),
            _ => {
                eprintln!(
                    "usage: casscf_response [--decapentaene <1|2>] [--scratch <dir>] | --counts"
                );
                std::process::exit(2);
            }
        }
    }
    let made = scratch_directory(scratch).and_then(|dir| match roots {
        Some(roots) => decapentaene(roots, &dir),
        None => water(&dir),
    });
    match made {
        Ok(true) => println!("every difference and residual within its bar"),
        Ok(false) => {
            println!("a difference or a residual is past its bar");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
