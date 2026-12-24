//! The walked surface integrals timed at gly5 (#5908): the numbers of the
//! README's `walk`.
//!
//! ```bash
//! cargo run --locked --release --example walk [-- --held]
//! ```
//!
//! gly5 at cc-pVDZ and cc-pVDZ-JKFIT, 302 points a sphere, the identity as
//! the density (nothing is screened, so any one costs the same). `--held`
//! also holds the tensor, 2.7 GB, after the fit, 1.1 GB, is dropped.

use std::path::Path;
use std::time::Instant;

use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::three_center::{pair_count, tensor_into};
use fb_solvation::esp::aux_set;
use fb_solvation::surface::{Options, Surface};
use fb_solvation::walk::{focks, potentials};

fn timed<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    println!("  {what:34} {:8.2} s", start.elapsed().as_secs_f64());
    out
}

fn main() {
    let held = std::env::args().any(|a| a == "--held");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    let molecule = fb_io::xyz::read_xyz(&path, 0, 1).expect("the geometry reads");
    let place = |set: fb_basis::BasisStamp| {
        set.primitive_normalized()
            .place(&molecule)
            .expect("the set has every element")
    };
    let basis = place(fb_io::basis::resolve_basis("cc-pVDZ").expect("carried"));
    let fitting = place(fb_io::basis::resolve_aux_basis("cc-pVDZ-JKFIT").expect("carried"));
    let surface = Surface::new(&molecule, &Options::default()).expect("the cavity is built");
    let (nao, n) = (basis.nao_sphe() as usize, surface.len());
    println!(
        "gly5: {nao} functions, {n} points, {} threads",
        rayon::current_num_threads()
    );
    let density: Vec<f64> = (0..nao * nao)
        .map(|k| f64::from(u8::from(k % (nao + 1) == 0)))
        .collect();
    {
        let fit = timed("Fit::new", || {
            Fit::new(&basis, &fitting).expect("it factors")
        });
        timed("jk", || jk(&fit, &density));
    }
    let aux = aux_set(&surface);
    let q = vec![1.0; n];
    for batch in [16, 256] {
        timed(&format!("a potential, batch {batch}"), || {
            potentials(&basis, &aux, &[&density], batch)
        });
    }
    for k in [1, 3, 9] {
        timed(&format!("{k} potentials, batch 64"), || {
            potentials(&basis, &aux, &vec![density.as_slice(); k], 64)
        });
        timed(&format!("{k} Fock terms, batch 64"), || {
            focks(&basis, &aux, &vec![q.as_slice(); k], 64)
        });
    }
    if held {
        let mut tensor = vec![0.0; pair_count(nao) * n];
        timed("the held tensor, once", || {
            tensor_into(&basis, &aux, &mut tensor);
        });
        let tensor = faer::MatRef::from_column_major_slice(&tensor, n, pair_count(nao));
        let d = vec![1.0; pair_count(nao)];
        let d = faer::MatRef::from_column_major_slice(&d, d.len(), 1);
        let v = timed("a potential, held", || tensor * d);
        timed("a Fock term, held", || tensor.transpose() * &v);
    }
}
