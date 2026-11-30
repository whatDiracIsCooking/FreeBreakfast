//! `mp2 [--frozen N] [--aux-rows N] [--occ-block N] [--streamed]
//! [--mem-per-gpu BYTES] XYZ BASIS AUX [CHARGE]`: the DF-RHF energy of the
//! molecule (Angstrom) through `fb-steps`, then its DF-MP2 correlation
//! energy over the same fit, with the time of each phase. `--frozen N`
//! leaves the lowest N occupied orbitals out; `--aux-rows`, `--occ-block`
//! and `--streamed` cut the device phases narrower than the card would
//! (`Shape`); `--mem-per-gpu` sets the run's `[eri] mem_per_gpu`.

use std::path::PathBuf;
use std::time::Instant;

use fb_core_gpu::budget::Backing;
use fb_mp2::{Shape, config, df_mp2};
use fb_steps::run;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut frozen = 0;
    let mut shape = Shape::default();
    let mut mem = None;
    while let Some(flag) = args.first().filter(|a| a.starts_with("--")).cloned() {
        args.remove(0);
        let mut value = |name: &str| -> usize {
            if args.is_empty() {
                eprintln!("{name} takes a number");
                std::process::exit(2);
            }
            args.remove(0).parse().unwrap_or_else(|_| {
                eprintln!("{name} takes a number");
                std::process::exit(2);
            })
        };
        match flag.as_str() {
            "--frozen" => frozen = value("--frozen"),
            "--aux-rows" => shape.aux_rows = Some(value("--aux-rows")),
            "--occ-block" => shape.occ_block = Some(value("--occ-block")),
            "--mem-per-gpu" => mem = Some(value("--mem-per-gpu") as u64),
            "--streamed" => shape.streamed = true,
            _ => {
                eprintln!("unknown flag {flag}");
                std::process::exit(2);
            }
        }
    }
    if args.len() < 3 {
        eprintln!(
            "usage: mp2 [--frozen N] [--aux-rows N] [--occ-block N] [--streamed] \
             [--mem-per-gpu BYTES] XYZ BASIS AUX [CHARGE]"
        );
        std::process::exit(2);
    }
    let xyz = PathBuf::from(&args[0]);
    let charge = args
        .get(3)
        .map_or(0, |c| c.parse().expect("CHARGE is an integer"));
    let config = config(&xyz, &args[1], &args[2], charge, mem).expect("the config");
    let t0 = Instant::now();
    let run = run(config, Backing::Real).expect("the DF-RHF run");
    let scf_time = t0.elapsed();
    println!("DF-RHF run     {:.3} s", scf_time.as_secs_f64());
    let t0 = Instant::now();
    let r = df_mp2(run, frozen, &shape).expect("the DF-MP2 energy");
    let mp2_time = t0.elapsed();
    let e = r.correlation;
    println!("E(DF-RHF)      = {:.12} Eh", r.scf);
    println!("E_os           = {:.12} Eh", e.opposite_spin);
    println!("E_ss           = {:.12} Eh", e.same_spin);
    println!("E_corr(MP2)    = {:.12} Eh", e.total());
    println!("E(DF-MP2)      = {:.12} Eh", r.scf + e.total());
    println!("E_corr(SCS)    = {:.12} Eh", e.scs());
    println!(
        "nocc {} (frozen {frozen}) | nvir {} | naux {}",
        r.active.0, r.active.1, r.naux
    );
    println!(
        "time: transform {:.3} s ({} aux batches) | pair energies {:.3} s \
         ({} block pairs of {} occupied, {}; host reduction {:.3} s) | MP2 {:.3} s",
        r.transform.wall.as_secs_f64(),
        r.transform.pieces,
        r.energy.wall.as_secs_f64(),
        r.energy.pieces,
        r.energy.width,
        if r.energy.resident {
            "B_ia resident"
        } else {
            "B_ia streamed"
        },
        r.energy.host.as_secs_f64(),
        mp2_time.as_secs_f64()
    );
}
