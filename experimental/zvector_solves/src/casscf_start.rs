//! The CASSCF at point 2 of a step from orbitals and CI extrapolated over
//! points 0 and 1 (#4859).
//!
//! - **The frame** ([`extrapolate`]): point 2's frame is the carried
//!   start's, F, point 1's orbitals carried into S₂ block by block as the
//!   `casscf` step carries a file ([`carry`]); no C₂ is read, which the
//!   start would not have. Each C_k (k = 0, 1) is rotated into it by its
//!   MO overlap U_k = C_kᵀ S₂ F a block at a time: the core and the
//!   virtuals by U_k's polar factor (a rotation within either block is
//!   redundant, so the one nearest F is taken), the active block by a
//!   permutation and signs only, each of F's active orbitals matched to the
//!   C_k orbital of its largest |U_k| (point 1's order kept), and C_k's CI
//!   vectors carried along with that permutation and those signs (a
//!   determinant's phase, [`relabel`]).
//! - **The extrapolation**: X = 2 C₁′ − C₀′ a block, carried into S₂
//!   like F, so ‖Xᵀ S₂ X − 1‖ is rounding and the step's own carry of the
//!   file is the identity; with the CI, each root's 2 c₁′ − s_r c₀′,
//!   s_r the sign of c₀′ᵀ c₁′, then orthonormalized over the roots by
//!   Löwdin.
//! - **The counts** ([`Counts`]): each start's CASSCF through
//!   `fb_steps::run`, its `fb_mcscf::solve` lines captured ([`install_logger`],
//!   [`take_lines`]): the first macro iteration's |g| and Davidson
//!   iterations, the macro iterations, the CI response's sigmas, and the
//!   loop's J/K passes from `casscf.json`.
//!
//! The host's linear algebra is a cyclic Jacobi ([`eigh`]): the matrices
//! are a block of n_ao at most, a few hundred.

use std::path::Path;
use std::sync::Mutex;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};

use crate::Point;

// The captured lines.

static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Warnings and up to stderr, and `fb_mcscf::solve`'s info lines kept.
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Warn || m.target() == "fb_mcscf::solve"
    }
    fn log(&self, record: &log::Record<'_>) {
        if record.target() == "fb_mcscf::solve" && record.level() <= log::Level::Info {
            LINES.lock().unwrap().push(record.args().to_string());
        } else if record.level() <= log::Level::Warn {
            eprintln!("{}: {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

/// Install this module's logger, once, first thing (in place of the
/// harness's: no Z-vector solve runs here).
///
/// # Panics
/// If another logger is installed.
pub fn install_logger() {
    log::set_boxed_logger(Box::new(Capture)).expect("one logger");
    log::set_max_level(log::LevelFilter::Info);
}

/// The `fb_mcscf::solve` lines said since the last call.
pub fn take_lines() -> Vec<String> {
    std::mem::take(&mut *LINES.lock().unwrap())
}

/// `lines` cut after each CASSCF's `converged in` line: one run's a part.
#[must_use]
pub fn runs(lines: &[String]) -> Vec<Vec<String>> {
    let mut out = vec![Vec::new()];
    for l in lines {
        out.last_mut().expect("one part").push(l.clone());
        if l.starts_with("mcscf: converged in") {
            out.push(Vec::new());
        }
    }
    out.retain(|p| !p.is_empty());
    out
}

/// One start's CASSCF, by its lines, its `casscf.json` and its point.
#[derive(Clone, Debug)]
pub struct Counts {
    /// ‖g‖ at the start's orbitals and CI: the first macro iteration's.
    pub first_gradient: f64,
    /// The first macro iteration's Davidson iterations (0 when it was
    /// rejected or converged, which do not say them).
    pub first_davidson: usize,
    pub macro_iterations: usize,
    /// The loop's J/K passes (`casscf.json`'s `jk_passes`).
    pub jk_passes: usize,
    /// The CI response's sigmas over the steps, its solves' and H′c's.
    pub response_sigmas: usize,
    /// The Davidson iterations the accepted, unconverged iterations said.
    pub davidson: usize,
    /// The run's seconds, its SCF and B among them.
    pub seconds: f64,
    /// `Σ_r w_r E_r` and the converged ‖g‖.
    pub energy: f64,
    pub gradient_norm: f64,
}

/// The number after `key` in `line`, up to the next space.
fn after<T: std::str::FromStr>(line: &str, key: &str) -> Option<T> {
    line.split(key)
        .nth(1)?
        .trim_start()
        .split(' ')
        .next()?
        .parse()
        .ok()
}

/// One run's [`Counts`] from its `lines`, the directory `out` it wrote
/// `casscf.json` to, and its `point`.
///
/// # Errors
/// `Numerical` for no first macro line or a record without `jk_passes`;
/// `Io` for one that cannot be read.
pub fn counts(lines: &[String], out: &Path, point: &Point) -> Result<Counts> {
    let first = lines
        .iter()
        .find(|l| l.starts_with("mcscf: macro   1  E ") || l.starts_with("mcscf: converged in"))
        .ok_or_else(|| Error::numerical(format!("{}: no first macro line", point.name)))?;
    let first_gradient =
        after(first, "|g| = ").ok_or_else(|| Error::numerical(format!("no |g| in '{first}'")))?;
    let first_davidson = after(first, "  ci ").unwrap_or(0);
    let mut response_sigmas = 0;
    let mut davidson = 0;
    for l in lines {
        if l.contains(" step: micro ") {
            let solves: usize = after(l, " sigmas ").unwrap_or(0);
            let h: usize = after(l, " + ").unwrap_or(0);
            response_sigmas += solves + h;
        } else if l.contains("  dw = ") {
            davidson += after::<usize>(l, "  ci ").unwrap_or(0);
        }
    }
    let path = out.join("casscf.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
    let jk_passes = text
        .split("\"jk_passes\":")
        .nth(1)
        .and_then(|r| {
            r.trim_start()
                .split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse()
                .ok()
        })
        .ok_or_else(|| Error::numerical(format!("{}: no jk_passes", path.display())))?;
    Ok(Counts {
        first_gradient,
        first_davidson,
        macro_iterations: point.iterations,
        jk_passes,
        response_sigmas,
        davidson,
        seconds: point.seconds,
        energy: point
            .energies
            .iter()
            .zip(&point.weights)
            .map(|(e, w)| e * w)
            .sum(),
        gradient_norm: point.gradient_norm,
    })
}

// The host's linear algebra, column-major.

/// Aᵀ B, A `n × p`, B `n × q`: `p × q`.
fn atb(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let (p, q) = (a.len() / n, b.len() / n);
    let mut out = vec![0.0; p * q];
    for j in 0..q {
        let bj = &b[j * n..(j + 1) * n];
        for i in 0..p {
            out[i + p * j] = a[i * n..(i + 1) * n]
                .iter()
                .zip(bj)
                .map(|(x, y)| x * y)
                .sum();
        }
    }
    out
}

/// A B, A `n × p`, B `p × q`: `n × q`.
fn ab(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let p = a.len() / n;
    let q = b.len() / p.max(1);
    let mut out = vec![0.0; n * q];
    for j in 0..q {
        let column = &mut out[j * n..(j + 1) * n];
        for k in 0..p {
            let x = b[k + p * j];
            if x != 0.0 {
                for (y, v) in column.iter_mut().zip(&a[k * n..(k + 1) * n]) {
                    *y += v * x;
                }
            }
        }
    }
    out
}

/// The eigenvalues and eigenvectors (columns) of the symmetric `a`,
/// `m × m`, by cyclic Jacobi to rounding.
///
/// # Errors
/// `Numerical` when 100 sweeps leave it undiagonalized.
pub fn eigh(a: &[f64], m: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut a = a.to_vec();
    let mut v = vec![0.0; m * m];
    for i in 0..m {
        v[i + m * i] = 1.0;
    }
    for _ in 0..100 {
        // A sweep that rotates nothing ends it: every |a_pq| is rounding
        // beside its diagonal pair's.
        let mut rotated = false;
        for q in 1..m {
            for p in 0..q {
                let apq = a[p + m * q];
                if apq.abs() <= 1e-18 * (a[p + m * p] * a[q + m * q]).abs().sqrt() || apq == 0.0 {
                    continue;
                }
                rotated = true;
                let theta = (a[q + m * q] - a[p + m * p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // Columns p and q, then rows p and q.
                for k in 0..m {
                    let (x, y) = (a[k + m * p], a[k + m * q]);
                    a[k + m * p] = c * x - s * y;
                    a[k + m * q] = s * x + c * y;
                }
                for k in 0..m {
                    let (x, y) = (a[p + m * k], a[q + m * k]);
                    a[p + m * k] = c * x - s * y;
                    a[q + m * k] = s * x + c * y;
                }
                for k in 0..m {
                    let (x, y) = (v[k + m * p], v[k + m * q]);
                    v[k + m * p] = c * x - s * y;
                    v[k + m * q] = s * x + c * y;
                }
                a[p + m * q] = 0.0;
                a[q + m * p] = 0.0;
            }
        }
        if !rotated {
            let w = (0..m).map(|i| a[i + m * i]).collect();
            return Ok((w, v));
        }
    }
    Err(Error::numerical(format!(
        "Jacobi: a {m} × {m} matrix not diagonal in 100 sweeps"
    )))
}

/// `a^(-1/2)` of the symmetric positive definite `a`, `m × m`.
///
/// # Errors
/// [`eigh`]'s; `Numerical` for an eigenvalue at or below 1e-10 of the
/// largest.
fn inverse_sqrt(a: &[f64], m: usize) -> Result<Vec<f64>> {
    let (w, v) = eigh(a, m)?;
    let top = w.iter().copied().fold(0.0_f64, f64::max);
    if w.iter().any(|&x| x <= 1e-10 * top) {
        return Err(Error::numerical(format!(
            "an inverse root of a {m} × {m} matrix with an eigenvalue {:.3e} of {top:.3e}",
            w.iter().copied().fold(f64::INFINITY, f64::min)
        )));
    }
    let mut out = vec![0.0; m * m];
    for k in 0..m {
        let f = 1.0 / w[k].sqrt();
        let vk = &v[k * m..(k + 1) * m];
        for j in 0..m {
            let x = f * vk[j];
            for i in 0..m {
                out[i + m * j] += vk[i] * x;
            }
        }
    }
    Ok(out)
}

/// `c`'s columns, `n × n` in the blocks' order, carried into the overlap
/// `s` block by block as the `casscf` step's start carries a file: each
/// block B of `sizes`' columns has the carried blocks before it, P,
/// projected out, B − P (Pᵀ S B), then B (Bᵀ S B)^(-1/2).
///
/// # Errors
/// [`inverse_sqrt`]'s.
pub fn carry(c: &[f64], s: &[f64], n: usize, sizes: [usize; 3]) -> Result<Vec<f64>> {
    let mut out: Vec<f64> = Vec::with_capacity(c.len());
    let mut first = 0;
    for m in sizes {
        if m == 0 {
            continue;
        }
        let mut b = c[first * n..(first + m) * n].to_vec();
        if first > 0 {
            let sb = ab(s, &b, n);
            let along = atb(&out, &sb, n);
            let p = ab(&out, &along, n);
            b.iter_mut().zip(&p).for_each(|(x, y)| *x -= y);
        }
        let btsb = atb(&b, &ab(s, &b, n), n);
        b = ab(&b, &inverse_sqrt(&btsb, m)?, n);
        out.extend_from_slice(&b);
        first += m;
    }
    Ok(out)
}

/// ‖Cᵀ S C − 1‖_max.
#[must_use]
pub fn orthonormality(c: &[f64], s: &[f64], n: usize) -> f64 {
    let m = c.len() / n;
    let ctsc = atb(c, &ab(s, c, n), n);
    (0..m)
        .flat_map(|j| (0..m).map(move |i| (i, j)))
        .map(|(i, j)| (ctsc[i + m * j] - f64::from(u8::from(i == j))).abs())
        .fold(0.0, f64::max)
}

/// The polar factor `u (uᵀ u)^(-1/2)`, `m × m`: the rotation nearest `u`.
fn polar(u: &[f64], m: usize) -> Result<Vec<f64>> {
    let utu = atb(u, u, m);
    Ok(ab(u, &inverse_sqrt(&utu, m)?, m))
}

/// The block `[first, first + m)` of the square `u`, `n × n`.
fn block(u: &[f64], n: usize, first: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for j in 0..m {
        for i in 0..m {
            out[i + m * j] = u[first + i + n * (first + j)];
        }
    }
    out
}

/// Root r's CI vectors over the active orbitals relabelled to φ′_i =
/// σ_i φ_{π(i)}: a determinant of the old orbitals {a} is σ's product over
/// its new labels {π⁻¹(a)} times the parity of their sort, a string of
/// each spin, in the full layout (`alpha`'s address major).
fn relabel(
    ci: &[f64],
    (alpha, beta): (&StringSet, &StringSet),
    perm: &[usize],
    sign: &[f64],
) -> Result<Vec<f64>> {
    let mut inverse = vec![0; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inverse[p] = i;
    }
    let map = |set: &StringSet| -> Result<Vec<(usize, f64)>> {
        set.strings()
            .iter()
            .map(|&s| {
                let labels: Vec<usize> = (0..perm.len())
                    .filter(|a| s >> a & 1 == 1)
                    .map(|a| inverse[a])
                    .collect();
                let mut phase: f64 = labels.iter().map(|&i| sign[i]).product();
                for x in 0..labels.len() {
                    for y in x + 1..labels.len() {
                        if labels[x] > labels[y] {
                            phase = -phase;
                        }
                    }
                }
                let string = labels.iter().fold(0_u64, |w, &i| w | 1 << i);
                let at = set
                    .address(string)
                    .ok_or_else(|| Error::numerical("a relabelled string not in its set"))?;
                Ok((at, phase))
            })
            .collect()
    };
    let (ma, mb) = (map(alpha)?, map(beta)?);
    let dim = alpha.count() * beta.count();
    let mut out = vec![0.0; ci.len()];
    for (old, new) in ci.chunks(dim).zip(out.chunks_mut(dim)) {
        for (ia, &(ja, pa)) in ma.iter().enumerate() {
            for (ib, &(jb, pb)) in mb.iter().enumerate() {
                new[ja * mb.len() + jb] = pa * pb * old[ia * mb.len() + ib];
            }
        }
    }
    Ok(out)
}

/// A point's orbitals and CI in the frame F: [`extrapolate`]'s C_k′ and
/// c_k′, and the active block's match.
pub struct Framed {
    pub c: Vec<f64>,
    pub ci: Vec<f64>,
    /// F's active orbital i is σ_i times the point's `perm[i]`.
    pub perm: Vec<usize>,
    pub sign: Vec<f64>,
}

/// `point`'s C and CI rotated into the frame `f` in the overlap `s`
/// (the module doc).
///
/// # Errors
/// `Numerical` when two of F's active orbitals match one of the point's;
/// [`polar`]'s and [`relabel`]'s.
pub fn framed(point: &Point, f: &[f64], s: &[f64]) -> Result<Framed> {
    let (n, nc, na) = point.space;
    let nv = n - nc - na;
    let u = atb(&point.c, &ab(s, f, n), n);
    let mut c = vec![0.0; n * n];
    for (first, m) in [(0, nc), (nc + na, nv)] {
        if m == 0 {
            continue;
        }
        let r = polar(&block(&u, n, first, m), m)?;
        let rotated = ab(&point.c[first * n..(first + m) * n], &r, n);
        c[first * n..(first + m) * n].copy_from_slice(&rotated);
    }
    let mut perm = Vec::with_capacity(na);
    let mut sign = Vec::with_capacity(na);
    for i in 0..na {
        let (j, x) = (0..na)
            .map(|j| (j, u[nc + j + n * (nc + i)]))
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("an active orbital");
        if perm.contains(&j) {
            return Err(Error::numerical(format!(
                "{}: two of the frame's active orbitals match its active orbital {j}",
                point.name
            )));
        }
        perm.push(j);
        sign.push(x.signum());
        let (to, from) = (nc + i, nc + j);
        for p in 0..n {
            c[p + n * to] = x.signum() * point.c[p + n * from];
        }
    }
    let alpha = StringSet::new(na, point.electrons.0)?;
    let beta = StringSet::new(na, point.electrons.1)?;
    let ci = relabel(&point.ci, (&alpha, &beta), &perm, &sign)?;
    Ok(Framed { c, ci, perm, sign })
}

/// The extrapolated start at point 2 from `p0` and `p1`, in point 2's
/// overlap `s2`.
pub struct Extrapolated {
    /// orth(2 C₁′ − C₀′), `n × n`.
    pub c: Vec<f64>,
    /// Point 1's CI in the frame, c₁′, the orbitals-only start's.
    pub ci_carried: Vec<f64>,
    /// Each root's 2 c₁′ − s_r c₀′, orthonormalized over the roots.
    pub ci: Vec<f64>,
    /// ‖Cᵀ S₂ C − 1‖_max.
    pub orthonormality: f64,
    /// The two points in the frame, their matches.
    pub frames: [Framed; 2],
    /// s_r, the sign of c₀′ᵀ c₁′.
    pub root_signs: Vec<f64>,
}

/// [`Extrapolated`] from `p0` and `p1` at point 2's overlap `s2`.
///
/// # Errors
/// `InvalidConfig` for two points of different spaces or roots;
/// [`carry`]'s, [`framed`]'s and [`inverse_sqrt`]'s.
pub fn extrapolate(p0: &Point, p1: &Point, s2: &[f64]) -> Result<Extrapolated> {
    let (n, nc, na) = p1.space;
    if p0.space != p1.space
        || p0.ci.len() != p1.ci.len()
        || s2.len() != n * n
        || p1.c.len() != n * n
    {
        return Err(Error::config("extrapolate: two points of other spaces"));
    }
    let sizes = [nc, na, n - nc - na];
    let f = carry(&p1.c, s2, n, sizes)?;
    let f0 = framed(p0, &f, s2)?;
    let f1 = framed(p1, &f, s2)?;
    let x: Vec<f64> = f1.c.iter().zip(&f0.c).map(|(a, b)| 2.0 * a - b).collect();
    let c = carry(&x, s2, n, sizes)?;
    let orthonormality = orthonormality(&c, s2, n);
    let roots = p1.weights.len();
    let dim = p1.ci.len() / roots;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    let mut root_signs = Vec::with_capacity(roots);
    let mut ci = vec![0.0; roots * dim];
    for r in 0..roots {
        let (c0, c1) = (
            &f0.ci[r * dim..(r + 1) * dim],
            &f1.ci[r * dim..(r + 1) * dim],
        );
        let s = dot(c0, c1).signum();
        root_signs.push(s);
        for ((y, a), b) in ci[r * dim..(r + 1) * dim].iter_mut().zip(c1).zip(c0) {
            *y = 2.0 * a - s * b;
        }
    }
    let m = atb(&ci, &ci, dim);
    let ci = ab(&ci, &inverse_sqrt(&m, roots)?, dim);
    Ok(Extrapolated {
        c,
        ci_carried: f1.ci.clone(),
        ci,
        orthonormality,
        frames: [f0, f1],
        root_signs,
    })
}

/// `casscf_orbitals.npy` (`c`, `n × n`) and `casscf_ci.npy` (`ci`, `dim ×
/// roots`), both Fortran order, into `dir`, a `[casscf] start = "input"`'s.
///
/// # Errors
/// A write's.
pub fn write_start(dir: &Path, c: &[f64], ci: &[f64], roots: usize) -> Status {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(format!("{}: {e}", dir.display())))?;
    let n = (c.len() as f64).sqrt().round() as usize;
    fb_io::npy::write_npy(&dir.join("casscf_orbitals.npy"), &[n, n], c)?;
    fb_io::npy::write_npy(&dir.join("casscf_ci.npy"), &[ci.len() / roots, roots], ci)
}

/// `[casscf]`'s lines for a start from a file: `active` and `start`
/// dropped and `start = "input"` set, as `path::points` carries a point.
#[must_use]
pub fn from_input(lines: &str) -> String {
    let mut out: String = lines
        .lines()
        .filter(|l| {
            let key = l.split('=').next().unwrap_or("").trim();
            key != "active" && key != "start"
        })
        .map(|l| format!("{l}\n"))
        .collect();
    out.push_str("start = \"input\"\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symmetric positive definite S, `n × n`, near 1.
    fn metric(n: usize) -> Vec<f64> {
        let mut s = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                s[i + n * j] = if i == j {
                    1.0
                } else {
                    0.1 / (1.0 + (i + j) as f64)
                };
            }
        }
        s
    }

    #[test]
    fn a_carry_is_orthonormal_and_eigh_reconstructs() {
        let n = 9;
        let s = metric(n);
        let (w, v) = eigh(&s, n).unwrap();
        let mut back = vec![0.0; n * n];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    back[i + n * j] += v[i + n * k] * w[k] * v[j + n * k];
                }
            }
        }
        let error = back
            .iter()
            .zip(&s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(error < 1e-14, "{error}");
        let c: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7919) % 13) as f64 / 13.0 + f64::from(u8::from(i % (n + 1) == 0)))
            .collect();
        let carried = carry(&c, &s, n, [2, 3, 4]).unwrap();
        assert!(orthonormality(&carried, &s, n) < 1e-13);
    }

    #[test]
    fn eigh_finishes_at_a_few_hundred() {
        let n = 300;
        let s = metric(n);
        let root = inverse_sqrt(&s, n).unwrap();
        let x = ab(&ab(&root, &s, n), &root, n);
        let error = (0..n * n)
            .map(|i| (x[i] - f64::from(u8::from(i % (n + 1) == 0))).abs())
            .fold(0.0, f64::max);
        assert!(error < 1e-12, "{error}");
    }

    #[test]
    fn a_relabel_by_a_swap_and_its_inverse_is_the_identity() {
        let alpha = StringSet::new(4, 2).unwrap();
        let ci: Vec<f64> = (0..36).map(|i| i as f64 - 17.5).collect();
        let (perm, sign) = ([1, 0, 3, 2], [1.0, -1.0, 1.0, -1.0]);
        let once = relabel(&ci, (&alpha, &alpha), &perm, &sign).unwrap();
        assert!(once != ci);
        // φ′_i = σ_i φ_{π(i)} undone: φ_j = σ_{π⁻¹(j)} φ′_{π⁻¹(j)}.
        let inverse = [1, 0, 3, 2];
        let back_sign: Vec<f64> = inverse.iter().map(|&i| sign[i]).collect();
        let back = relabel(&once, (&alpha, &alpha), &inverse, &back_sign).unwrap();
        assert_eq!(back, ci);
    }
}
