//! The demonstration: `reference [--scratch <dir>]`.
//!
//! Converges each of the five methods' small references and reproduces a
//! number of its run from the handed-over arrays alone: S, h and E_nn from
//! `fb-integrals-host`, B built afresh, host loops for the rest. One line
//! a check; exits 1 if one is past its bar.

use std::path::PathBuf;
use std::sync::Arc;

use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_hessian_levers::{
    Active, Fit, Reference, Spec, converge, fitted, mo_block, provenance, scratch_directory,
};

/// CᵀSC's, and the CI rows' orthonormality: round-off times the overlap's
/// condition.
const ORTHONORMAL: f64 = 1e-10;
/// First order in the SCF's 1e-10 commutator.
const RHF: f64 = 1e-8;
/// The same C and ε: round-off.
const MP2: f64 = 1e-9;
/// The energy and the amplitudes at most one 1e-9 update apart.
const CCSD: f64 = 1e-8;
/// ⟨c|H|c⟩ over the same C and c: round-off, and the CI's residual to
/// second order.
const ROOT: f64 = 1e-9;

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// max |CᵀMC − 1|, `m` the metric, or 1 with none; `n` rows a column.
fn orthonormality(c: &[f64], m: Option<&[f64]>, n: usize) -> f64 {
    let image: Vec<f64> = match m {
        Some(m) => (c.chunks(n))
            .flat_map(|x| m.chunks(n).map(|row| dot(row, x)).collect::<Vec<_>>())
            .collect(),
        None => c.to_vec(),
    };
    let mut worst = 0.0_f64;
    for (i, x) in c.chunks(n).enumerate() {
        for (j, y) in image.chunks(n).enumerate() {
            let off = (dot(x, y) - f64::from(u8::from(i == j))).abs();
            // A NaN is the worst, not skipped.
            worst = if off <= worst { worst } else { off };
        }
    }
    worst
}

/// ⟨x|h|y⟩.
fn element(h: &[f64], x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    h.chunks(n).zip(x).map(|(row, x)| x * dot(row, y)).sum()
}

/// Σ_i ε_i + ½ tr(D h) + E_nn.
fn rhf_energy(r: &Reference) -> f64 {
    let (n, h) = (r.n_ao, r.core_hamiltonian());
    let occupied = r.c.chunks(n).zip(&r.epsilon).take(r.n_occ);
    occupied.map(|(c, e)| e + element(&h, c, c)).sum::<f64>() + r.nuclear_repulsion()
}

/// (ia|jb) over the active occupied orbitals past `frozen` and the
/// virtuals, `i a` by `j b`, with `(n_act, n_vir)`.
fn pairs(r: &Reference, (fit, b): (&Fit, &[f64]), frozen: usize) -> (Vec<f64>, usize, usize) {
    let n = r.n_ao;
    let (o, v) = (r.n_occ - frozen, r.c.len() / n - r.n_occ);
    let (active, virtuals) = (&r.c[n * frozen..n * r.n_occ], &r.c[n * r.n_occ..]);
    let b = mo_block(fit, b, active, virtuals);
    let ov = o * v;
    let mut g = vec![0.0; ov * ov];
    for row in b.chunks(ov) {
        for (x, into) in row.iter().zip(g.chunks_mut(ov)) {
            into.iter_mut().zip(row).for_each(|(g, y)| *g += x * y);
        }
    }
    (g, o, v)
}

/// Σ [2 (ia|jb) − (ib|ja)] τ(i, a, j, b).
fn pair_sum(
    (g, o, v): &(Vec<f64>, usize, usize),
    tau: impl Fn(usize, usize, usize, usize) -> f64,
) -> f64 {
    let (o, v) = (*o, *v);
    let at = |i: usize, a: usize, j: usize, b: usize| g[(i * v + a) * o * v + j * v + b];
    let mut e = 0.0;
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    e += (2.0 * at(i, a, j, b) - at(i, b, j, a)) * tau(i, a, j, b);
                }
            }
        }
    }
    e
}

/// ⟨c|H|c⟩ of each root: the frozen core's E and h_eff and (tu|vw) over
/// B, then H = Σ k_tu E_tu + ½ Σ (tu|vw) E_tu E_vw with
/// k_tu = h_eff,tu − ½ Σ_v (tv|vu), each E_tu |c⟩ held.
fn root_energies(r: &Reference, active: &Active, (fit, b): (&Fit, &[f64])) -> Result<Vec<f64>> {
    let (n, nc, a) = (r.n_ao, active.n_core, active.n_act);
    let m = nc + a;
    let orbitals = &active.c[..n * m];
    let b = mo_block(fit, b, orbitals, orbitals);
    let eri = |p: usize, q: usize, s: usize, t: usize| -> f64 {
        b.chunks(m * m).map(|b| b[p * m + q] * b[s * m + t]).sum()
    };
    let h = r.core_hamiltonian();
    let h = |p: usize, q: usize| element(&h, &orbitals[n * p..][..n], &orbitals[n * q..][..n]);
    let core = |p: usize, q: usize| -> f64 {
        (0..nc)
            .map(|i| 2.0 * eri(p, q, i, i) - eri(p, i, i, q))
            .sum()
    };
    let e_core = r.nuclear_repulsion() + (0..nc).map(|i| 2.0 * h(i, i) + core(i, i)).sum::<f64>();
    let (mut k, mut g) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
    for t in 0..a {
        for u in 0..a {
            let (p, q) = (nc + t, nc + u);
            let half: f64 = (nc..m).map(|v| eri(p, v, v, q)).sum();
            k[t * a + u] = h(p, q) + core(p, q) - 0.5 * half;
            for vw in 0..a * a {
                g[(t * a + u) * a * a + vw] = eri(p, q, nc + vw / a, nc + vw % a);
            }
        }
    }
    let alpha = StringSet::new(a, active.electrons.0)?;
    let beta = StringSet::new(a, active.electrons.1)?;
    let (na, nb) = (alpha.count(), beta.count());
    let dim = na * nb;
    let energy = |c: &[f64]| {
        // E_tu |c⟩ at [t a + u].
        let mut e = vec![0.0; a * a * dim];
        for i in 0..na {
            for j in 0..nb {
                let x = c[i * nb + j];
                for l in alpha.replacements(i) {
                    let at = usize::from(l.p) * a + usize::from(l.q);
                    e[at * dim + l.target as usize * nb + j] += f64::from(l.sign) * x;
                }
                for l in beta.replacements(j) {
                    let at = usize::from(l.p) * a + usize::from(l.q);
                    e[at * dim + i * nb + l.target as usize] += f64::from(l.sign) * x;
                }
            }
        }
        let image = |tu: usize| &e[tu * dim..][..dim];
        let mut sum = e_core * dot(c, c);
        for t in 0..a {
            for u in 0..a {
                sum += k[t * a + u] * dot(c, image(t * a + u));
                // ⟨c|E_tu is (E_ut |c⟩)ᵀ.
                let bra = image(u * a + t);
                for vw in 0..a * a {
                    sum += 0.5 * g[(t * a + u) * a * a + vw] * dot(bra, image(vw));
                }
            }
        }
        sum
    };
    Ok(active.ci.chunks(dim).map(energy).collect())
}

/// One method's checks: what, the difference, the bar.
fn checks(r: &Reference) -> Result<Vec<(String, f64, f64)>> {
    let (n, s) = (r.n_ao, r.overlap());
    let mut out = vec![
        (
            "the SCF's CᵀSC − 1".into(),
            orthonormality(&r.c, Some(&s), n),
            ORTHONORMAL,
        ),
        (
            "the RHF energy".into(),
            (rhf_energy(r) - r.scf_energy).abs(),
            RHF,
        ),
    ];
    if r.mp2.is_none() && r.ccsd.is_none() && r.active.is_none() {
        return Ok(out);
    }
    let fit = Arc::new(Fit::new(r));
    let b = fitted(&fit)?;
    if let Some(mp2) = &r.mp2 {
        let g = pairs(r, (&fit, &b), mp2.frozen);
        let (v, e) = (g.2, &r.epsilon);
        let e_mp2 = pair_sum(&g, |i, a, j, b| {
            let held = e[mp2.frozen + i] + e[mp2.frozen + j] - e[r.n_occ + a] - e[r.n_occ + b];
            g.0[(i * v + a) * g.1 * v + j * v + b] / held
        });
        out.push((
            "the MP2 pair sum".into(),
            (e_mp2 - mp2.correlation).abs(),
            MP2,
        ));
    }
    if let Some(cc) = &r.ccsd {
        let g = pairs(r, (&fit, &b), cc.frozen);
        let (o, v) = (g.1, g.2);
        // f_ia is the SCF's commutator, 1e-10: its term is dropped.
        let e_cc = pair_sum(&g, |i, a, j, b| {
            cc.t2[((i * o + j) * v + a) * v + b] + cc.t1[i * v + a] * cc.t1[j * v + b]
        });
        out.push((
            "the CCSD energy".into(),
            (e_cc - cc.correlation).abs(),
            CCSD,
        ));
    }
    if let Some(active) = &r.active {
        let dim = active.ci.len() / active.weights.len();
        out.push((
            "the CASSCF's CᵀSC − 1".into(),
            orthonormality(&active.c, Some(&s), n),
            ORTHONORMAL,
        ));
        out.push((
            "the CI rows' c·c − 1".into(),
            orthonormality(&active.ci, None, dim),
            ORTHONORMAL,
        ));
        let found = root_energies(r, active, (&fit, &b))?;
        for (root, (x, y)) in found.iter().zip(&active.energies).enumerate() {
            out.push((format!("root {root}'s ⟨c|H|c⟩"), (x - y).abs(), ROOT));
        }
    }
    Ok(out)
}

fn run(scratch: Option<PathBuf>) -> Result<bool> {
    let scratch = scratch_directory(scratch)?;
    println!("{}", provenance()?);
    let mut passed = true;
    for spec in [
        Spec::rhf(),
        Spec::mp2(),
        Spec::ccsd(),
        Spec::casscf(),
        Spec::nevpt2(1),
        Spec::nevpt2(3),
    ] {
        let r = converge(&spec, &scratch)?;
        println!(
            "\n{}: E_SCF {:.10}, {} AOs, {} occupied, {:.2} s, {}",
            r.name,
            r.scf_energy,
            r.n_ao,
            r.n_occ,
            r.seconds,
            r.dir.display()
        );
        if let Some(pt) = &r.nevpt2 {
            println!(
                "  handed over: E_corr {:?}, QD {:?}",
                pt.correlation, pt.states
            );
        }
        for (what, off, bar) in checks(&r)? {
            let ok = off <= bar;
            passed &= ok;
            let (sign, word) = if ok { ("<=", "ok") } else { (">", "FAIL") };
            println!("  {what}: {off:.2e} {sign} {bar:.0e}: {word}");
        }
    }
    Ok(passed)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut scratch = None;
    while let Some(arg) = args.next() {
        match (arg.as_str(), args.next()) {
            ("--scratch", Some(dir)) => scratch = Some(PathBuf::from(dir)),
            _ => {
                eprintln!("usage: reference [--scratch <dir>]");
                std::process::exit(2);
            }
        }
    }
    match run(scratch) {
        Ok(true) => println!("\nevery check within its bar"),
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
