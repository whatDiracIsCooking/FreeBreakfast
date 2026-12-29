//! `fb_mcscf::transition_dipoles` (tier 4) at the core-excited reference's
//! own orbitals and vectors (`tools/emit/hexs_reference.py`, `caspt2/hexs/`):
//! water's and the stretched ammonia's ground state to their four roots
//! with a hole in the 1s, each overlap and each component within 1e-10
//! a.u. (`docs/rasscf.md`, "The bars"), the same sums in another order;
//! and again with r and the charges about an origin 10 bohr away, within
//! 1e-10 of the first. Without the overlap-weighted core and nuclear term
//! the second moves by `10 N_act |⟨J|I⟩|`, up to 6e-2.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own host arrays; it reads its results back, the harness waits"
)]

use fb_ci::strings::DeviceStringSet;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_core_gpu::testing;
use fb_integrals_host::r_moment::moment_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::ras::Spec;
use fb_mcscf::transition_dipoles::{PER_PAIR, Spaces, Spans};

use crate::solve_hexs_device::{array, orbitals, record, scf};

/// An overlap and a dipole's component, a.u.
const BAR: f64 = 1e-10;
/// How far the second origin is, bohr.
const MOVED: f64 = 10.0;

/// Case `name`'s limits.
fn spec(name: &str) -> Spec {
    let r = record(name);
    let size = |key: &str| r[key].as_u64().expect(key) as usize;
    let holes = (size("min_holes"), Some(size("max_holes")));
    Spec::new([1, 4, 0], (3, 3), holes, None).expect("the spec")
}

/// The roots' CI vectors of case `name`, one after another.
fn vectors(name: &str) -> Vec<f64> {
    let roots = record(name)["energies"].as_array().expect("roots").len();
    let ci = array(name, "ci_ras.npy");
    let dim = ci.len() / roots;
    (0..ci.len())
        .map(|k| ci[k / dim + roots * (k % dim)])
        .collect()
}

/// The dipoles of `m`'s four roots from its ground state about each of two
/// origins, against the reference's and each other.
fn check(m: &str) {
    let ground = format!("{m}_ground");
    let (molecule, _) = scf(m);
    let basis = fb_io::basis::resolve_basis("6-31g")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let c = orbitals(&ground);
    let (n, m_occ, roots) = (c.len().isqrt(), 7, 4);
    assert_eq!(c.len(), n * n);
    let spaces = Spaces::new(&spec(&ground), &spec(m)).unwrap();

    let tables = testing::ledger(&[0]).unwrap();
    let books = tables.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let up = |x: &[f64]| testing::upload(&books, 0, stream, x).unwrap();
    let c = up(&c[..n * m_occ]);
    let (from, to) = (up(&vectors(&ground)), up(&vectors(m)));
    let charges = point_charges(&molecule);

    let run = |origin: [f64; 3]| -> Vec<f64> {
        let mut r = vec![0.0; 3 * n * n];
        moment_into(&basis, origin, 1, &mut r);
        let r = up(&r);
        let nuclear = [0, 1, 2].map(|k| {
            (charges.iter())
                .map(|q| q.charge * (q.position[k] - origin[k]))
                .sum()
        });
        let ledger = testing::ledger(&[0]).unwrap();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let set = &spaces.sets().0;
        let len = DeviceStringSet::staging_len(set);
        let (on, staging) = (device.span::<u64>(len), pinned.span::<u64>(len));
        let spans = Spans::new(&mut device, &mut pinned, &spaces, (n, 2), (1, roots));
        let budget = ledger.budget("dipoles");
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        ledger.finish(&["dipoles"], &[vec![]]).unwrap();
        let lease = ledger.lease("dipoles");
        let mut alpha = DeviceStringSet::new(lease.device(0, on), set);
        let both = (spaces.both(), spaces.both());
        let copy = alpha.upload_space(stream, set, both, lease.pinned(0, staging));
        copy.unwrap().sync().unwrap();
        let mut out = vec![f64::NAN; PER_PAIR * roots];
        spans
            .carve(&lease)
            .run(
                &gpu,
                (&spaces, (&alpha, &alpha)),
                (part(&r, 0, r.len()), nuclear),
                part(&c, 0, c.len()),
                (part(&from, 0, from.len()), part(&to, 0, to.len())),
                &mut out,
            )
            .unwrap();
        out
    };
    let got = run([0.0; 3]);
    let dipoles = format!("{m}_dipoles");
    let (mu, overlap) = (
        array(&dipoles, "dipole.npy"),
        array(&dipoles, "overlap.npy"),
    );
    let want: Vec<f64> = (0..roots)
        .flat_map(|k| [overlap[k], mu[k], mu[k + roots], mu[k + 2 * roots]])
        .collect();
    let off = max_abs_diff(&got, &want);
    println!("{m}: off the reference by {off:.1e}");
    assert!(off <= BAR, "{m}: off by {off:e}: {got:?} against {want:?}");

    let moved = run([MOVED, -MOVED, MOVED]);
    let off = max_abs_diff(&moved, &got);
    println!("{m}: about another origin off by {off:.1e}");
    assert!(off <= BAR, "{m}: the origin moves it by {off:e}");
}

/// Both molecules ([`check`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_core_excited_dipoles_are_the_references_about_any_origin() {
    check("h2o_631g_hexs114");
    check("nh3_str2_631g_hexs114");
}
