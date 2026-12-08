//! What the cubic's three part steps share (`docs/cubic.md`, "Steps"):
//! their terms are `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, each
//! summed over the splits of its triple where it has them
//! ([`sum_splits`]), and each one of the step's files, a `.npy` of shape
//! `[3 n_atom; 3]` in C order as it is held (`docs/step_files.md`,
//! "Files"), read in place of the work by its load, which writes the
//! bytes it read ([`cubes`]); with them the file lists, and the pure
//! pieces of `df_cubic` and `cubic_response` that need no step.

use fb_core::error_handling::Status;

use crate::bus::{Dims, Shared};
use crate::steps::{Entry, input};

/// `one_electron_cubic`'s files, E3's four terms then E2's three, in the `Output`'s
/// order.
pub(crate) const ONE_ELECTRON: [&str; 7] = [
    "kinetic_cubic.npy",
    "potential_cubic.npy",
    "overlap_cubic.npy",
    "nuclear_repulsion_cubic.npy",
    "kinetic_cubic_first_order.npy",
    "potential_cubic_first_order.npy",
    "overlap_cubic_first_order.npy",
];

/// `df_cubic`'s files, E3's, E2's and E1's parts, Coulomb's then exchange's.
pub(crate) const DF: [&str; 6] = [
    "df_cubic_e3_coulomb.npy",
    "df_cubic_e3_exchange.npy",
    "df_cubic_e2_coulomb.npy",
    "df_cubic_e2_exchange.npy",
    "df_cubic_e1_coulomb.npy",
    "df_cubic_e1_exchange.npy",
];

/// `cubic_response`'s files, its E1 terms and E0.
pub(crate) const RESPONSE: [&str; 2] = ["cubic_response_e1.npy", "cubic_response_e0.npy"];

/// `t`, `(3 n_atom)³` with `t[a][b][c]` symmetric in b and c, summed in
/// place over the three ways to split each triple into a pair and a
/// single: `t[z][x][y] + t[x][y][z] + t[y][x][z]` at every permutation of
/// `(x, y, z)`.
pub(crate) fn sum_splits(x3: usize, t: &mut [f64]) {
    let at = |a: usize, b: usize, c: usize| (a * x3 + b) * x3 + c;
    for x in 0..x3 {
        for y in x..x3 {
            for z in y..x3 {
                let sum = t[at(z, x, y)] + t[at(x, y, z)] + t[at(y, x, z)];
                for (a, b, c) in [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ] {
                    t[at(a, b, c)] = sum;
                }
            }
        }
    }
}

/// A cubic part step's files, `files` each of shape `[3 n_atom; 3]`, its
/// [`Entry::files`].
pub(crate) fn cube_files(files: &[&'static str], dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
    let x = 3 * dims.n_atom;
    (files.iter()).map(|&f| (f, Vec::from([x, x, x]))).collect()
}

/// Step `S`'s terms `terms` and its files `files`, one each in order: on
/// its load each read from `input` (setup checked its shape), then, when
/// the step writes, each written into `output` in C order, under a
/// temporary name then renamed ([`fb_io::npy::write_npy_c`]), at the
/// step's end; nothing with `output` unset (a test's).
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s, `Io` for a file gone or cut short
/// since setup; `Io`, naming the file that cannot be written.
pub(crate) fn cubes<'t, S: Entry>(
    shared: &Shared,
    files: &[&str],
    terms: impl IntoIterator<Item = &'t mut [f64]>,
) -> Status {
    let x = 3 * shared.dims.n_atom;
    let shape = [x, x, x];
    let config = &shared.config;
    for (file, term) in files.iter().zip(terms) {
        if shared.loads(S::NAME) {
            fb_io::npy::read_npy_c_into(&input::<S>(shared)?.join(file), &shape, term)?;
        }
        if let Some(dir) = config.output.as_ref().filter(|_| config.writes(S::NAME)) {
            fb_io::npy::write_npy_c(&dir.join(file), &shape, term)?;
        }
    }
    Ok(())
}

/// `U^z_o`, every row p and occupied column i, into `into`, `n × o`
/// column-major: `−½ S^z_pi` on the occupied rows, the CPHF's `U^z_ai` on
/// the virtual (`docs/cubic.md`, "The first-order quantities").
pub(crate) fn first_order_orbitals(
    z: usize,
    (n, o): (usize, usize),
    (s_first, u_vo): (&[f64], &[f64]),
    into: &mut [f64],
) {
    let v = n - o;
    for i in 0..o {
        for p in 0..n {
            into[p + n * i] = if p < o {
                -0.5 * s_first[n * n * z + p + n * i]
            } else {
                u_vo[v * o * z + (p - o) + v * i]
            };
        }
    }
}

/// Every BLAS extent of `cubic_response`'s run at runs of `s` atoms and blocks of `b`
/// left factors, each an i32.
pub(crate) fn extents_fit(dims: &Dims, s: usize, b: usize) -> bool {
    let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
    let w = 3 * s;
    [
        q.checked_mul(o * o).and_then(|v| v.checked_mul(w)),
        q.checked_mul(n).and_then(|v| v.checked_mul(b * o)),
        n.checked_mul(o).and_then(|v| v.checked_mul(x)),
        n.checked_mul(n).and_then(|v| v.checked_mul(w)),
        x.checked_mul(x).and_then(|v| v.checked_mul(x)),
        n.checked_mul(o).and_then(|v| v.checked_mul(w)),
    ]
    .into_iter()
    .all(|e| e.is_some_and(|e| i32::try_from(e).is_ok()))
}
