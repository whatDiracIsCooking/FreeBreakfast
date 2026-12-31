//! What a cold CASCI's Davidson takes: `casci_cap [--lrsb <dir>]
//! [--scratch <dir>]` (#7750).
//!
//! Runs `[casci]` and `[rasci]` through `fb-steps` and prints each run's
//! iterations, off its record, as rows of `docs/measured/casscf.md`, "The
//! CI's iterations": at decapentaene's converged SA2-CAS(10,10) orbitals,
//! at L-RSB's CAS(12,12) with `--lrsb` (`Spec::lrsb`), and over stretched
//! N₂'s CAS(6,6) at its SCF's, whose roots lie close together. The
//! singlets of a CAS run in the singlets, every other row by the penalty
//! alone. A run's failure is its row. Exits 1 if one fails, or if the
//! converged point's two singlets are not the CASSCF's within 1e-9 hartree.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_core_gpu::budget::Backing;
use fb_zvector_solves::{Spec, converge, install_logger};

/// One run: its row, the charge, the multiplicity, and the table's name and
/// lines.
type Case = (&'static str, i32, usize, &'static str, String);

/// `case`'s root energies and its Davidson's iterations, from its record.
fn solve(
    xyz: &Path,
    (what, charge, multiplicity, table, lines): &Case,
    input: Option<&Path>,
    out: &Path,
) -> Result<(Vec<f64>, u64), String> {
    // A run writes into a fresh directory; a row's lines name its roots.
    let roots: String = lines.chars().filter(char::is_ascii_digit).collect();
    let out = out.join(format!("{}-{roots}", what.replace(' ', "_")));
    let (top, start) = input.map_or_else(Default::default, |i| {
        (
            format!("input = \"{}\"\n", i.display()),
            "start = \"input\"\n",
        )
    });
    let text = format!(
        "output = \"{}\"\n{top}\n[molecule]\nxyz = \"{}\"\ncharge = {charge}\nmultiplicity = \
         {multiplicity}\n\n[basis]\nname = \"cc-pvdz\"\n\n[eri]\naux_basis = \
         \"cc-pvdz-jkfit\"\n\n[{table}]\n{lines}{start}",
        out.display(),
        xyz.display()
    );
    let config = fb_steps::Config::parse(&text, &out).map_err(|e| e.to_string())?;
    drop(fb_steps::run(config, Backing::Real).map_err(|e| e.to_string())?);
    let file = out.join(format!("{table}.json"));
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    // The record's two fields, with no JSON crate for them.
    let after = |key: &str| {
        let at = text
            .find(&format!("\"{key}\""))
            .ok_or(format!("no {key}"))?;
        Ok::<&str, String>(text[at + key.len() + 3..].trim_start())
    };
    let energies = after("energies")?;
    let end = energies.find(']').ok_or("energies end")?;
    let energies = (energies[1..end].split(','))
        .map(|v| v.trim().parse().map_err(|e| format!("{v}: {e}")))
        .collect::<Result<_, _>>()?;
    let count: String = (after("iterations")?.chars())
        .take_while(char::is_ascii_digit)
        .collect();
    Ok((energies, count.parse().map_err(|e| format!("{e}"))?))
}

fn main() {
    install_logger();
    let mut args = std::env::args().skip(1);
    let (mut lrsb, mut scratch) = (None, std::env::temp_dir().join("fb-casci-cap"));
    while let Some(arg) = args.next() {
        match (arg.as_str(), args.next().map(PathBuf::from)) {
            ("--lrsb", Some(dir)) => lrsb = Some(dir),
            ("--scratch", Some(dir)) => scratch = dir,
            _ => {
                eprintln!("usage: casci_cap [--lrsb <dir>] [--scratch <dir>]");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut ok = true;
    let mut row = |name: &str, xyz: &Path, case: &Case, input: Option<&Path>, want: &[f64]| {
        let clock = Instant::now();
        let solved = solve(xyz, case, input, &scratch.join(name));
        let seconds = clock.elapsed().as_secs_f64();
        match solved {
            Ok((energies, iterations)) => {
                let off =
                    (energies.iter().zip(want)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                let held = off <= 1e-9;
                ok &= held;
                println!(
                    "| {name} | {} | {} | {iterations} | {seconds:.1} s, {}off {off:.1e} |",
                    case.0,
                    energies.len(),
                    if held { "" } else { "FAIL " }
                );
            }
            Err(e) => {
                ok = false;
                println!("| {name} | {} | | FAIL | {e} |", case.0);
            }
        }
    };
    println!("| Molecule | Space and spin | Roots | Iterations | |\n|---|---|---|---|---|");

    let cas = |n: usize, e: usize, r: usize| format!("ncas = {n}\nnelecas = {e}\nnroots = {r}\n");
    let n2 = root.join("tests/data/n2_stretched.xyz");
    for r in [1, 2, 3, 6] {
        for case in [
            ("singlets", 0, 1, "casci", cas(6, 6, r)),
            ("triplets", 0, 3, "casci", cas(6, 6, r)),
            ("doublets of the cation", 1, 2, "casci", cas(6, 5, r)),
        ] {
            row("n2", &n2, &case, None, &[]);
        }
    }
    let ras = |n: [usize; 3], e: usize| {
        format!("ras = {n:?}\nnelecas = {e}\nmax_holes = 2\nmax_electrons = 2\nnroots = 2\n")
    };
    row(
        "n2",
        &n2,
        &("RAS singlets", 0, 1, "rasci", ras([2, 2, 2], 6)),
        None,
        &[],
    );

    let mut specs = vec![Spec::decapentaene(&root)];
    match &lrsb {
        Some(dir) => specs.push(Spec::lrsb(dir).expect("the L-RSB inputs")),
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    for spec in &specs {
        let point = converge(spec, &scratch).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let name = spec.name.split(' ').next().expect("a name");
        let input = scratch.join(name);
        let (n, q) = (point.space.2, spec.charge);
        // `[rasci]` reads a `[rasscf]` run's file: the same array.
        let from = input.join("casscf_orbitals.npy");
        std::fs::copy(from, input.join("rasscf_orbitals.npy")).expect("the orbitals");
        let runs = scratch.join(format!("{name}-runs"));
        std::fs::create_dir_all(&runs).expect("the runs' directory");
        let name = format!("{name}-runs");
        let singlets = ("singlets", q, 1, "casci", cas(n, n, 2));
        row(&name, &spec.xyz, &singlets, Some(&input), &point.energies);
        let mut cases: Vec<Case> = vec![
            ("triplets", q, 3, "casci", cas(n, n, 2)),
            (
                "doublets of the cation",
                q + 1,
                2,
                "casci",
                cas(n, n - 1, 2),
            ),
            (
                "RAS singlets",
                q,
                1,
                "rasci",
                ras([n / 2 - 1, 2, n / 2 - 1], n),
            ),
        ];
        if n == 10 {
            cases.push(("one singlet", q, 1, "casci", cas(n, n, 1)));
            cases.push(("four singlets", q, 1, "casci", cas(n, n, 4)));
            cases.push(("four triplets", q, 3, "casci", cas(n, n, 4)));
            cases.push(("quintets", q, 5, "casci", cas(n, n, 2)));
        }
        for case in &cases {
            row(&name, &spec.xyz, case, Some(&input), &[]);
        }
    }
    if !ok {
        std::process::exit(1);
    }
}
