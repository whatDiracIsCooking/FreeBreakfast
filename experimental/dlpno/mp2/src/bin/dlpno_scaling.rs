//! The alkane scaling of the close-out (#5535): all-trans n-butane,
//! n-octane, n-dodecane and n-hexadecane at paper I's defaults, each
//! against its canonical frozen-core DF-MP2. Butane and octane are the
//! committed goldens; dodecane and hexadecane are read from the directory
//! `reference/alkanes.py` writes (by default `.temp/dlpno-alkanes` under
//! the worktree root, untracked).
//!
//! Per alkane: [`dlpno_mp2`]'s per-stage wall times; the pairs kept of the
//! total; the mean PAO and fitting domains in atoms, per orbital, per kept
//! pair and extended (per orbital, over its pairs); the mean PNOs per
//! pair; the share of the dense `(μν|K)` the transformation computed.
//! Then the exponent of the total and of `transform` in the AO count,
//! fitted (least squares in log–log) over C8, C12 and C16, and the
//! two-point C8–C16 slope.
//!
//! The orbital and extended domains are not in [`Energy`]: they are read
//! from [`maps`], which reruns the pipeline's steps 1 to 4 with the same
//! calls outside the timed run.
//!
//! The output is the README's tables, markdown, on stdout. From
//! `experimental/dlpno/mp2`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_scaling [-- --dir <alkanes dir>]
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::doi::{self, doi};
use fb_dlpno_mp2::domains::{Domains, Inputs};
use fb_dlpno_mp2::energy::{Energy, dlpno_mp2};
use fb_dlpno_mp2::localize::{self, charge_center, dipole_integrals, localize};
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use fb_dlpno_mp2::pao::{Paos, ao_atoms};
use fb_dlpno_mp2::prescreen::{self, Lmos};
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;

/// The alkanes: (name, carbons, from the committed goldens).
const ALKANES: [(&str, usize, bool); 4] = [
    ("butane", 4, true),
    ("octane", 8, true),
    ("dodecane", 12, false),
    ("hexadecane", 16, false),
];

/// Mean domain sizes in atoms: PAO and fitting, per orbital, per kept
/// pair, extended.
struct Sizes {
    pao: [f64; 3],
    aux: [f64; 3],
}

/// One alkane's run.
struct Row {
    name: &'static str,
    carbons: usize,
    nao: usize,
    naux: usize,
    n_valence: usize,
    golden: f64,
    energy: Energy,
    sizes: Sizes,
}

/// Steps 1 to 4 of [`dlpno_mp2`] with the same calls in the same order,
/// from the golden's orbitals (the computed ones to the SCFs' convergence,
/// `tests/reference.rs`), so that no second SCF is run for the counts:
/// the LMOs, the PAOs, the DOIs, the pair list and every map.
///
/// # Errors
///
/// The same as [`dlpno_mp2`]'s for those steps.
fn maps(
    molecule: &TestMolecule,
    thresholds: &Thresholds,
) -> Result<(Domains, Vec<usize>, Vec<usize>, usize)> {
    let golden = molecule.golden()?;
    let basis = molecule.basis()?;
    let aux = molecule.aux_basis()?;
    let nao = golden.nao;
    let n = golden.n_valence();
    let origin = charge_center(&molecule.molecule);
    let dipoles = dipole_integrals(&basis, origin);
    let lmos = localize(
        &dipoles,
        nao,
        golden.valence(),
        golden.valence_energies(),
        origin,
        &localize::Options::default(),
    )?;
    let fock_diagonal: Vec<f64> = (0..n).map(|i| lmos.fock[i + i * n]).collect();
    let ao_atom = ao_atoms(&basis);
    let aux_atom = ao_atoms(&aux);
    let natoms = basis.natoms() as usize;
    let paos = Paos::new(
        &golden.s,
        &golden.c,
        &golden.mo_energy,
        golden.n_occupied,
        ao_atom.clone(),
    )?;
    let grid = doi::grid(&molecule.molecule)?;
    let doi_pao = doi(
        &basis,
        &grid.points,
        &grid.weights,
        &paos.coefficients,
        &lmos.coefficients,
    );
    let doi_lmo = doi(
        &basis,
        &grid.points,
        &grid.weights,
        &lmos.coefficients,
        &lmos.coefficients,
    );
    let orbitals = prescreen::orbitals(
        &Lmos {
            coefficients: &lmos.coefficients,
            centroids: &lmos.centroids,
            fock: &fock_diagonal,
        },
        &dipoles,
        &paos,
        &doi_pao,
        natoms,
        thresholds,
    )?;
    let pair_list = prescreen::pair_list(&orbitals, &doi_lmo, thresholds);
    let domains = Domains::new(
        &Inputs {
            nao,
            n_occ: n,
            n_atoms: natoms,
            lmo: &lmos.coefficients,
            pao: &paos.coefficients,
            overlap: &golden.s,
            doi: &doi_pao,
            pair_list: &pair_list.map,
            ao_atoms: &ao_atom,
            aux_atoms: &aux_atom,
        },
        thresholds,
    );
    Ok((domains, ao_atom, aux_atom, natoms))
}

/// The mean row length of `map`, a map over functions, in atoms.
fn mean_atoms(map: &SparseMap, atom_of: &[usize], natoms: usize) -> f64 {
    let atoms = map.contract(atom_of, natoms);
    atoms.nnz() as f64 / atoms.n_rows().max(1) as f64
}

fn sizes(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Sizes> {
    let (d, ao_atom, aux_atom, natoms) = maps(molecule, thresholds)?;
    let pao = |m: &SparseMap| mean_atoms(m, &ao_atom, natoms);
    let aux = |m: &SparseMap| mean_atoms(m, &aux_atom, natoms);
    Ok(Sizes {
        pao: [pao(&d.lmo_pao), pao(&d.pair_pao), pao(&d.ext_pao)],
        aux: [aux(&d.lmo_aux), aux(&d.pair_aux), aux(&d.ext_aux)],
    })
}

/// The least-squares slope of `ln y` against `ln x`.
fn exponent(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let logs: Vec<(f64, f64)> = points.iter().map(|&(x, y)| (x.ln(), y.ln())).collect();
    let (mx, my) = logs
        .iter()
        .fold((0.0, 0.0), |(a, b), &(x, y)| (a + x / n, b + y / n));
    let sxy: f64 = logs.iter().map(|&(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = logs.iter().map(|&(x, _)| (x - mx) * (x - mx)).sum();
    sxy / sxx
}

fn default_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.temp/dlpno-alkanes")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = match args.as_slice() {
        [] => default_dir(),
        [flag, dir] if flag == "--dir" => PathBuf::from(dir),
        _ => {
            eprintln!("usage: dlpno_scaling [--dir <alkanes dir>]");
            return ExitCode::FAILURE;
        }
    };
    match run(&dir) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_scaling: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(dir: &Path) -> Result<()> {
    let thresholds = Thresholds::default();
    let mut rows = Vec::new();
    for (name, carbons, committed) in ALKANES {
        let molecule = if committed {
            molecules::load(name)?
        } else {
            molecules::load_in(dir, name).map_err(|e| {
                Error::config(format!(
                    "{name}: {e} (write it with reference/alkanes.py, or pass --dir)"
                ))
            })?
        };
        let golden = molecule.golden()?;
        eprintln!("{name}: nao {}, naux {}", golden.nao, golden.naux);
        let energy = dlpno_mp2(&molecule, &thresholds)?;
        eprintln!(
            "  E {:.10} in {:.2} s",
            energy.correlation(),
            energy.timings.total().as_secs_f64()
        );
        rows.push(Row {
            name,
            carbons,
            nao: golden.nao,
            naux: golden.naux,
            n_valence: golden.n_valence(),
            golden: golden.e_corr_df_mp2.expect("a golden has it"),
            sizes: sizes(&molecule, &thresholds)?,
            energy,
        });
    }
    print(&rows);
    Ok(())
}

fn print(rows: &[Row]) {
    println!(
        "n-alkanes at defaults; {} cores, {} rayon threads; release, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    println!();
    println!(
        "| Alkane | AOs | Aux | LMOs | E_corr (Eh) | Canonical (Eh) | Recovery | ΔE_PNO (Eh) \
         | ΔE_DIP (Eh) | Pairs kept / total | PNOs / pair | (μν\\|K) computed |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for r in rows {
        let e = &r.energy;
        let total = r.n_valence * (r.n_valence + 1) / 2;
        println!(
            "| C{} ({}) | {} | {} | {} | {:.8} | {:.8} | {:.4}% | {:+.3e} | {:+.3e} | {} / {} \
             | {:.2} | {:.4} |",
            r.carbons,
            r.name,
            r.nao,
            r.naux,
            r.n_valence,
            e.correlation(),
            r.golden,
            100.0 * e.correlation() / r.golden,
            e.delta_e_pno,
            e.delta_e_dip,
            e.pairs_kept(),
            total,
            e.mean_pnos,
            e.integrals as f64 / e.dense_integrals as f64,
        );
    }
    println!();
    println!(
        "| Alkane | PAO atoms: orbital / pair / extended | Fitting atoms: orbital / pair / extended |"
    );
    println!("|---|---|---|");
    for r in rows {
        let (p, a) = (&r.sizes.pao, &r.sizes.aux);
        println!(
            "| C{} | {:.2} / {:.2} / {:.2} | {:.2} / {:.2} / {:.2} |",
            r.carbons, p[0], p[1], p[2], a[0], a[1], a[2]
        );
    }
    println!();
    println!(
        "| Alkane | localize | pao | doi | prescreen | domains | transform | pairs | overlaps \
         | residual | total |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for r in rows {
        let t = &r.energy.timings;
        let s = [
            t.localize,
            t.pao,
            t.doi,
            t.prescreen,
            t.domains,
            t.transform,
            t.pairs,
            t.overlaps,
            t.residual,
        ];
        let cells: Vec<String> = s
            .iter()
            .map(|d| format!("{:.3}", d.as_secs_f64()))
            .collect();
        println!(
            "| C{} | {} | **{:.3}** |",
            r.carbons,
            cells.join(" | "),
            t.total().as_secs_f64()
        );
    }
    let large: Vec<&Row> = rows.iter().filter(|r| r.carbons >= 8).collect();
    let fit = |f: &dyn Fn(&Row) -> f64| {
        let points: Vec<(f64, f64)> = large.iter().map(|r| (r.nao as f64, f(r))).collect();
        let two = [points[0], points[points.len() - 1]];
        (exponent(&points), exponent(&two))
    };
    let total = fit(&|r| r.energy.timings.total().as_secs_f64());
    let transform = fit(&|r| r.energy.timings.transform.as_secs_f64());
    println!();
    println!(
        "| Wall time ~ N_AO^k, C8 to C16 | k, fitted over C8, C12, C16 | k, C8 and C16 alone |"
    );
    println!("|---|---|---|");
    println!("| total | {:.2} | {:.2} |", total.0, total.1);
    println!("| transform | {:.2} | {:.2} |", transform.0, transform.1);
}
