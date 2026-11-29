//! `rhf-gradient [--terms] [--aux-rows N] [--two-rooms] XYZ BASIS AUX [CHARGE]`: the
//! DF-RHF energy of the molecule (Angstrom) through `fb-steps`, then its
//! analytic gradient, each term printed per atom, with the time of each half
//! and of each device stage. `--terms` splits the two-electron term into
//! Coulomb and exchange, at the price of a second `ssgeri3` launch per
//! batch. `--aux-rows N` caps each of B's and Γ's aux batches at N
//! functions; otherwise a batch is as wide as the card holds.
//! `--two-rooms` gives the copy ring's buffers a room per batch parity, so
//! a batch's copies run beside the batch before's compute; it halves the
//! batch width, and is off by default (README, "Measured").

use std::path::PathBuf;
use std::time::Instant;

use fb_core_gpu::budget::Backing;
use fb_rhf_gradient::gradient::{Converged, df_rhf_gradient_batched};
use fb_steps::{ScfStep, run};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut split = false;
    let mut aux_rows = None;
    let mut two_rooms = false;
    while let Some(flag) = args.first().filter(|a| a.starts_with("--")).cloned() {
        args.remove(0);
        match flag.as_str() {
            "--terms" => split = true,
            "--two-rooms" => two_rooms = true,
            "--aux-rows" => {
                aux_rows = Some(args.remove(0).parse::<usize>().expect("--aux-rows N"));
            }
            _ => {
                eprintln!("unknown flag {flag}");
                std::process::exit(2);
            }
        }
    }
    if args.len() < 3 {
        eprintln!(
            "usage: rhf-gradient [--terms] [--aux-rows N] [--two-rooms] XYZ BASIS AUX [CHARGE]"
        );
        std::process::exit(2);
    }
    let xyz = PathBuf::from(&args[0]);
    let charge = args
        .get(3)
        .map_or(0, |c| c.parse().expect("CHARGE is an integer"));
    let config = fb_rhf_gradient::config(&xyz, &args[1], &args[2], charge).expect("the config");
    let t0 = Instant::now();
    let run = run(config, Backing::Real).expect("the DF-RHF run");
    let scf_time = t0.elapsed();
    {
        let scf = run.plan.output(ScfStep);
        assert!(scf.converged(), "the SCF converged");
        println!(
            "E = {:.12} Eh after {} iterations, {:.3} s",
            scf.energy(),
            scf.iterations(),
            scf_time.as_secs_f64()
        );
    }
    let converged = Converged::take(run).expect("a converged run");
    let (g, t) =
        df_rhf_gradient_batched(&converged, split, aux_rows, two_rooms).expect("the gradient");
    let n_atom = g.total.len() / 3;
    let mut terms = vec![
        ("kinetic", &g.kinetic),
        ("potential", &g.potential),
        ("overlap", &g.overlap),
        ("two-electron", &g.two_electron),
    ];
    if let (Some(j), Some(k)) = (&g.coulomb, &g.exchange) {
        terms.push(("coulomb", j));
        terms.push(("exchange", k));
    }
    terms.push(("nuclear", &g.nuclear_repulsion));
    terms.push(("total", &g.total));
    for (name, v) in terms {
        println!("{name}:");
        for a in 0..n_atom {
            println!(
                "  {a:3} {:18.12} {:18.12} {:18.12}",
                v[3 * a],
                v[3 * a + 1],
                v[3 * a + 2]
            );
        }
    }
    let drift: Vec<f64> = (0..3)
        .map(|k| (0..n_atom).map(|a| g.total[3 * a + k]).sum())
        .collect();
    println!(
        "sum over atoms: {:.3e} {:.3e} {:.3e}",
        drift[0], drift[1], drift[2]
    );
    println!(
        "time: host S/T/V {:.3} s | device {:.3} s | host metric {:.3} s | gradient {:.3} s",
        t.host_one_electron.as_secs_f64(),
        t.device.as_secs_f64(),
        t.host_metric.as_secs_f64(),
        t.total.as_secs_f64()
    );
    println!("  device: {} aux batches", t.batches);
    for (name, d) in &t.device_stages {
        println!("  device: {name:36} {:.3} s", d.as_secs_f64());
    }
}
