//! `df_hessian`'s cross terms with `U = X C_o` held across the walks
//! (#7862, `cross_terms.md`): `cross_terms [--gly5] [--scratch <dir>]`.
//!
//! On water, or with `--gly5` on gly5, runs today's call,
//! `EriManager::hessian`, then [`walk::cross_terms`] with U on the card, in
//! host memory or rebuilt, over every occupied pair or each once, on the
//! same L, M¹, C and fitted pairs. Prints the table and each run's stages.
//! Exits 1 past the bar.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod block;
mod step;
mod walk;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_core_gpu::flow::ScopeTime;
use fb_hessian_levers::{
    Fit, Row, Spec, converge, provenance, repository, scratch_directory, table,
};

use step::{Case, Measured, measure};
use walk::{Home, Regions, Sizes, Variant};

/// Every term against today's, of today's largest element of that term.
const BAR: f64 = 1e-12;

/// max |x − y| / max |y| over both terms; a NaN is kept.
fn error(x: &[Vec<f64>; 2], y: &[Vec<f64>; 2]) -> f64 {
    let one = |x: &[f64], y: &[f64]| {
        let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
        off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
    };
    let (j, k) = (one(&x[0], &y[0]), one(&x[1], &y[1]));
    if j <= k { k } else { j }
}

/// The flops of today's gemms and trsms at `w` columns a batch, by stage.
fn today_flops(s: &Sizes, w: usize) -> [(&'static str, f64); 6] {
    let [n, q, o, a] = [s.n, s.q, s.o, s.n_atom].map(|x| x as f64);
    let walks = s.o.div_ceil(w) as f64;
    [
        ("X C", 6.0 * q * n * n * o),
        ("X L", 6.0 * q * n * n * o * walks),
        ("Y and Z", 12.0 * q * n * o * o),
        ("M^x", 12.0 * q * q * o * o),
        ("trsm", 3.0 * a * q * q * o * o),
        ("Gram", 2.0 * (3.0 * a).powi(2) * q * o * o),
    ]
}

/// The scope `name` under `parent`, summed over the GPUs' threads.
fn scope(scopes: &[ScopeTime], name: &str) -> (u64, f64) {
    (scopes.iter().filter(|s| s.name == name)).fold((0, 0.0), |(n, t), s| {
        (n + s.count, t + s.total.as_secs_f64())
    })
}

fn today_row(case: &str, m: &Measured, error: Option<f64>) -> Row {
    let (s, w) = (&m.sizes, m.today.columns);
    println!("\n{case}, today at {w} columns a batch:\n");
    println!("| Stage | Closings | Seconds | Gflop |\n|---|---|---|---|");
    let flops = today_flops(s, w);
    for name in [
        "cross terms",
        "X",
        "X^T",
        "g^x",
        "X C",
        "X L",
        "Y and Z",
        "columns up",
        "M^x",
        "trsm",
        "Gram",
        "sums",
    ] {
        let (count, seconds) = scope(&m.scopes, name);
        let f = flops.iter().find(|f| f.0 == name).map_or(0.0, |f| f.1);
        println!("| {name} | {count} | {seconds:.3} | {:.1} |", f / 1e9);
    }
    Row {
        case: case.into(),
        variant: format!("today, w = {w}"),
        device: (held(s), m.today.bytes.0 as u64),
        host: m.today.bytes.1 as u64,
        counts: vec![
            ("walks", s.o.div_ceil(w) as f64),
            ("kernel passes", s.o.div_ceil(w) as f64),
            ("pairs", (s.o * s.o) as f64),
            ("flops", flops.iter().map(|f| f.1).sum()),
            ("bytes moved", (8 * s.q * s.o * s.o) as f64),
        ],
        seconds: scope(&m.scopes, "cross terms").1,
        error,
    }
}

/// L, M¹, C_o and D.
fn held(s: &Sizes) -> u64 {
    8 * (4 * s.q * s.q + s.n * s.o + s.n * s.n) as u64
}

fn rows(case: &str, m: &Measured, variants: &[Variant]) -> Vec<Row> {
    let s = &m.sizes;
    let mut rows = vec![today_row(case, m, None)];
    for (v, ran) in variants.iter().zip(&m.ran) {
        let name = format!(
            "{}{}, w = {}",
            match v.home {
                Home::Rebuilt => "U rebuilt",
                Home::Card => "U on the card",
                Home::Pinned => "U pinned",
                Home::Heap => "U on the heap",
            },
            if v.once { ", pairs once" } else { "" },
            v.columns
        );
        println!("\n{case}, {name}:\n");
        println!("| Stage | Closings | Seconds | Gflop | GB moved |\n|---|---|---|---|---|");
        for (stage, t) in &ran.meter.stages {
            println!(
                "| {stage} | {} | {:.3} | {:.1} | {:.3} |",
                t.closings,
                t.seconds,
                t.flops / 1e9,
                t.bytes / 1e9
            );
        }
        let batches = v.batches(s.o);
        let whole = 24 * (s.n * s.q * s.o) as u64;
        let slot = Regions::new(s, v).device.bytes() as u64;
        let columns = 8 * (s.q * s.o * v.columns) as u64;
        let (card, host) = match v.home {
            Home::Rebuilt => (0, 0),
            Home::Card => (whole, 0),
            Home::Pinned => (0, whole),
            Home::Heap => (0, whole + 24 * (s.n * s.nb * s.o) as u64),
        };
        let passes = if v.home == Home::Rebuilt {
            batches.len()
        } else {
            1
        };
        rows.push(Row {
            case: case.into(),
            variant: name,
            device: (held(s) + card, slot - card),
            host: host + columns,
            counts: vec![
                ("walks", batches.len() as f64),
                ("kernel passes", passes as f64),
                (
                    "pairs",
                    batches.iter().map(|b| b.0.len() * b.1.len()).sum::<usize>() as f64,
                ),
                ("flops", ran.meter.total(|t| t.flops)),
                ("bytes moved", ran.meter.total(|t| t.bytes)),
            ],
            seconds: ran.seconds,
            error: Some(error(&ran.terms, &m.today.terms)),
        });
    }
    rows
}

/// Today's at `widths`, the variants beside the first.
fn case(
    name: &str,
    xyz: PathBuf,
    widths: [usize; 2],
    variants: &[Variant],
    scratch: &Path,
) -> Result<Vec<Row>> {
    let reference = converge(&Spec::new(name, xyz, ""), scratch)?;
    println!("{name}: converged in {:.1} s", reference.seconds);
    let fit = Arc::new(Fit::new(&reference));
    let c = reference.c[..reference.n_ao * reference.n_occ].to_vec();
    let wide = measure(Case {
        fit: Arc::clone(&fit),
        c: c.clone(),
        store: None,
        today: widths[0],
        tight: true,
        variants: variants.to_vec(),
    })?;
    let mut out = rows(name, &wide, variants);
    let narrow = measure(Case {
        fit,
        c,
        store: Some(Arc::clone(&wide.store)),
        today: widths[1],
        tight: true,
        variants: Vec::new(),
    })?;
    let off = error(&narrow.today.terms, &wide.today.terms);
    out.insert(1, today_row(name, &narrow, Some(off)));
    Ok(out)
}

fn run(gly5: bool, scratch: Option<PathBuf>) -> Result<bool> {
    let scratch = scratch_directory(scratch)?;
    let variant = |home, columns, once| Variant {
        home,
        columns,
        once,
    };
    use Home::{Card, Heap, Pinned, Rebuilt};
    let water = [
        variant(Rebuilt, 2, false),
        variant(Rebuilt, 2, true),
        variant(Card, 2, false),
        variant(Card, 2, true),
        variant(Pinned, 2, false),
        variant(Pinned, 2, true),
        variant(Heap, 1, true),
        variant(Pinned, 5, false),
    ];
    let root = repository();
    let all = if gly5 {
        let variants = [
            variant(Card, 12, false),
            variant(Pinned, 12, false),
            variant(Pinned, 4, false),
            variant(Heap, 4, false),
            variant(Rebuilt, 12, true),
            variant(Pinned, 12, true),
            variant(Pinned, 4, true),
            variant(Pinned, 1, true),
        ];
        let xyz = root.join("tests/data/gly5.xyz");
        case("gly5", xyz, [12, 4], &variants, &scratch)?
    } else {
        let xyz = root.join("examples/water.xyz");
        case("water", xyz, [5, 2], &water, &scratch)?
    };
    println!("\n{}\n\n{}", provenance()?, table(&all));
    // A NaN is past the bar.
    Ok(all.iter().all(|r| r.error.is_none_or(|e| e <= BAR)))
}

fn main() {
    let (mut gly5, mut scratch) = (false, None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match (arg.as_str(), &mut scratch) {
            ("--gly5", _) => gly5 = true,
            ("--scratch", to) => match args.next() {
                Some(dir) => *to = Some(PathBuf::from(dir)),
                None => usage(),
            },
            _ => usage(),
        }
    }
    match run(gly5, scratch) {
        Ok(true) => println!("every difference within {BAR:.0e}"),
        Ok(false) => {
            println!("a difference is past {BAR:.0e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

fn usage() -> ! {
    eprintln!("usage: cross_terms [--gly5] [--scratch <dir>]");
    std::process::exit(2);
}
