//! Points along a step at constant velocity, and λ's transport between
//! them by the MO overlap (#4853).
//!
//! - **The points** ([`points`]): for a converged point's geometry x₀ and
//!   its moved one x₁, x_k = x₀ + k (x₁ − x₀) at k = 0, 1, 2, the
//!   stand-in for three consecutive MD steps. Each is a state-averaged
//!   CASSCF converged through `fb_steps::run` by the harness's
//!   [`converge`]; k ≥ 1 is carried from k − 1's orbitals and CI
//!   (`[casscf] start = "input"`, its `active` line dropped: the carried
//!   orbitals are in the CASSCF's own order). Each point keeps S at its
//!   geometry, the overlap step's integral (`s_overlap::overlap` at the
//!   placed basis, square).
//! - **The physical columns** ([`solve`]): H, H̃ and H's diagonal built as
//!   the harness's point step builds them, then two columns, each solved
//!   by the baseline (`BlockTenants::solve`) and checked by the harness's
//!   [`unreduced`]: root 1's g_1 with no CI rows, and the CASSCF
//!   coupling's g^(01) at `nac::tolerance`. No seeded column: a random row
//!   has nothing to carry.
//! - **The transport** ([`transport`]): λ's orbital rows through the MO
//!   overlap `U = C_kᵀ S_{k+1} C_{k+1}`, `κ' = Uᵀ κ U` read back at the
//!   non-redundant pairs; its CI rows root by root, each by the sign of
//!   the root's overlap `c_r^kᵀ c_r^{k+1}`, then projected off every root
//!   at k + 1; the coupling's column, bilinear in roots 0 and 1, is also
//!   times the product of their two signs. By the MO overlap, not by an AO density: the Z-vector's
//!   rows are pair rotations in the point's own MO frame.
//!
//! The step is a copy of the harness's `PointS` (which keeps its pieces
//! private to the crate) with the two columns in its three's place.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, Lease, Ledger};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::response_tolerance_for;

use crate::{
    Column, EriS, Point, PointOutput, PointS, RING, Results, Run, Shared, Spec, TOLERANCE,
    baseline, converge, download, norm, unreduced, upload,
};

/// The points along a step: x₀, x₁ and the continuation's x₂.
pub const POINTS: usize = 3;

/// A converged point along the step, and S at its geometry.
#[derive(Clone)]
pub struct Along {
    /// The point's index along the path: x_k = x₀ + k (x₁ − x₀) on
    /// [`points`]' straight line.
    pub k: usize,
    /// The converged point: C, the CI and the energies.
    pub point: Point,
    /// S, `n_ao × n_ao` column-major (symmetric).
    pub overlap: Vec<f64>,
}

/// An xyz file's atoms, in its own units (Ångström).
///
/// # Errors
/// `InvalidConfig` for a file it cannot read or parse.
pub fn read_xyz(path: &Path) -> Result<Vec<(String, [f64; 3])>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::config(format!("{}: {e}", path.display())))?;
    let bad = |why: &str| Error::config(format!("{}: {why}", path.display()));
    let mut lines = text.lines();
    let count: usize = lines
        .next()
        .and_then(|l| l.trim().parse().ok())
        .ok_or_else(|| bad("no atom count"))?;
    lines.next();
    let atoms = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut f = l.split_whitespace();
            let element = f
                .next()
                .ok_or_else(|| bad("an empty atom line"))?
                .to_owned();
            let mut r = [0.0; 3];
            for x in &mut r {
                *x = f
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(|| bad("an atom line without three coordinates"))?;
            }
            Ok((element, r))
        })
        .collect::<Result<Vec<_>>>()?;
    if atoms.len() != count {
        return Err(bad("its atom count is not its atoms'"));
    }
    Ok(atoms)
}

/// x₀ + k (x₁ − x₀) written as an xyz file at `to`.
fn continued(x0: &Path, x1: &Path, k: usize, to: &Path) -> Result<()> {
    let (a, b) = (read_xyz(x0)?, read_xyz(x1)?);
    if a.len() != b.len() || a.iter().zip(&b).any(|(p, q)| p.0 != q.0) {
        return Err(Error::config(format!(
            "{} and {}: not the same atoms in the same order",
            x0.display(),
            x1.display()
        )));
    }
    let mut text = format!(
        "{}\nx0 + {k} (x1 - x0), x0 {}, x1 {} (Angstrom)\n",
        a.len(),
        x0.display(),
        x1.display()
    );
    for ((element, p), (_, q)) in a.iter().zip(&b) {
        let x = |i: usize| p[i] + k as f64 * (q[i] - p[i]);
        text.push_str(&format!(
            "{element} {:.12} {:.12} {:.12}\n",
            x(0),
            x(1),
            x(2)
        ));
    }
    std::fs::write(to, text).map_err(|e| Error::config(format!("{}: {e}", to.display())))
}

/// `[casscf]`'s lines carried from an earlier point: `active` dropped (the
/// carried orbitals are the CASSCF's own order) and `start = "input"`.
fn carried(lines: &str) -> String {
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

/// S at `point`'s geometry in cc-pVDZ, square: the overlap step's integral.
fn overlap(point: &Point) -> Result<Vec<f64>> {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")?
        .primitive_normalized()
        .place(&point.molecule)?;
    let n = basis.nao_sphe() as usize;
    let packed = fb_integrals_host::s_overlap::overlap(&basis);
    let mut s = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            s[p + n * r] = v;
            s[r + n * p] = v;
        }
    }
    Ok(s)
}

/// The [`POINTS`] points along the step from `spec`'s geometry x₀ to
/// `moved`'s x₁, each converged by [`converge`] into `scratch/k<k>` (which
/// must not hold the point's directory yet): k = 0 as `spec` says, k ≥ 1
/// carried from k − 1's run (`start = "input"`). Each x_k for k ≥ 1 is
/// written to `scratch/x<k>.xyz`.
///
/// # Errors
/// An xyz file's read or write, x₀ and x₁ of other atoms, a run's, or S's
/// basis.
pub fn points(spec: &Spec, moved: &Path, scratch: &Path) -> Result<Vec<Along>> {
    let mut later = Vec::with_capacity(POINTS - 1);
    for k in 1..POINTS {
        let at = scratch.join(format!("x{k}.xyz"));
        continued(&spec.xyz, moved, k, &at)?;
        later.push(at);
    }
    points_through(spec, &later, scratch)
}

/// The points from `spec`'s geometry x₀ through `later`'s x₁, x₂, …,
/// each converged by [`converge`] into `scratch/k<k>` (which must not
/// hold the point's directory yet), k ≥ 1 carried from k − 1's run, as
/// [`points`] does for its straight line. #5982's Verlet path names x₂.
///
/// # Errors
/// A run's, or S's basis.
pub fn points_through(spec: &Spec, later: &[PathBuf], scratch: &Path) -> Result<Vec<Along>> {
    let first = spec.name.split(' ').next().unwrap_or("point");
    let mut input = spec.input.clone();
    let mut along = Vec::with_capacity(later.len() + 1);
    for k in 0..=later.len() {
        let xyz = if k == 0 {
            spec.xyz.clone()
        } else {
            later[k - 1].clone()
        };
        let at = Spec {
            name: format!("{}, k = {k}", spec.name),
            xyz,
            charge: spec.charge,
            casscf: if k == 0 {
                spec.casscf.clone()
            } else {
                carried(&spec.casscf)
            },
            input,
        };
        let dir: PathBuf = scratch.join(format!("k{k}"));
        std::fs::create_dir_all(&dir)
            .map_err(|e| Error::config(format!("{}: {e}", dir.display())))?;
        let point = converge(&at, &dir)?;
        input = Some(dir.join(first));
        let overlap = overlap(&point)?;
        along.push(Along { k, point, overlap });
    }
    Ok(along)
}

/// λ = (`orbital`, `ci`) at `from` carried to `to`: the orbital rows
/// through `U = C_fromᵀ S_to C_to`, `κ' = Uᵀ κ U` at the non-redundant
/// pairs (`κ_pq = x_pq`, `κ_qp = −x_pq`, p > q); root r's CI rows times
/// the sign s_r of `c_r^fromᵀ c_r^to`, then projected off every root at
/// `to`. A column whose right-hand side is bilinear in two roots, the
/// coupling's g^(IJ) of `pair` (I, J), flips with their signs too: the
/// whole λ is then times `s_I s_J`. From a point to itself it is the
/// identity to rounding.
///
/// # Errors
/// `InvalidConfig` for two points of different spaces, roots or AO
/// counts, a λ of other lengths, or a pair past the roots.
pub fn transport(
    from: &Along,
    to: &Along,
    (orbital, ci): (&[f64], &[f64]),
    pair: Option<(usize, usize)>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (a, b) = (&from.point, &to.point);
    let (m, nc, na) = a.space;
    let pairs = Pairs::new(m, nc, na)?;
    let n = a.c.len() / m.max(1);
    if b.space != a.space
        || b.ci.len() != a.ci.len()
        || b.weights.len() != a.weights.len()
        || to.overlap.len() != n * n
        || b.c.len() != a.c.len()
        || orbital.len() != pairs.count()
        || ci.len() != a.ci.len()
        || pair.is_some_and(|(i, j)| i.max(j) >= a.weights.len())
    {
        return Err(Error::config(format!(
            "transport from {} to {}: not the same space, or λ of other lengths",
            a.name, b.name
        )));
    }
    // T = S_to C_to, then U = C_fromᵀ T.
    let mut t = vec![0.0; n * m];
    for j in 0..m {
        let column = &mut t[j * n..(j + 1) * n];
        for nu in 0..n {
            let c = b.c[nu + n * j];
            if c != 0.0 {
                for (x, s) in column.iter_mut().zip(&to.overlap[nu * n..(nu + 1) * n]) {
                    *x += s * c;
                }
            }
        }
    }
    let mut u = vec![0.0; m * m];
    for j in 0..m {
        for i in 0..m {
            u[i + m * j] = a.c[i * n..(i + 1) * n]
                .iter()
                .zip(&t[j * n..(j + 1) * n])
                .map(|(x, y)| x * y)
                .sum();
        }
    }
    // κ, then V = κ U and κ'_pq = Σ_i U_ip V_iq at the pairs.
    let mut kappa = vec![0.0; m * m];
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                kappa[p + m * q] = orbital[at];
                kappa[q + m * p] = -orbital[at];
            }
        }
    }
    let mut v = vec![0.0; m * m];
    for q in 0..m {
        let column = &mut v[q * m..(q + 1) * m];
        for j in 0..m {
            let x = u[j + m * q];
            if x != 0.0 {
                for (y, k) in column.iter_mut().zip(&kappa[j * m..(j + 1) * m]) {
                    *y += k * x;
                }
            }
        }
    }
    // The roots' signs, and the column's own.
    let signs: Vec<f64> = root_overlaps(from, to).iter().map(|o| o.signum()).collect();
    let parity = pair.map_or(1.0, |(i, j)| signs[i] * signs[j]);
    let mut moved = vec![0.0; pairs.count()];
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                moved[at] = parity
                    * u[p * m..(p + 1) * m]
                        .iter()
                        .zip(&v[q * m..(q + 1) * m])
                        .map(|(x, y)| x * y)
                        .sum::<f64>();
            }
        }
    }
    // The CI rows root by root, signs aligned, then off every root at `to`.
    let dim = a.ci.len() / a.weights.len();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    let mut rows = vec![0.0; ci.len()];
    for (r, block) in rows.chunks_mut(dim).enumerate() {
        let sign = parity * signs[r];
        for (x, y) in block.iter_mut().zip(&ci[r * dim..(r + 1) * dim]) {
            *x = sign * y;
        }
        for c in b.ci.chunks(dim) {
            let along = dot(block, c);
            for (x, y) in block.iter_mut().zip(c) {
                *x -= along * y;
            }
        }
    }
    Ok((moved, rows))
}

/// Each root's overlap `c_r^fromᵀ c_r^to`, whose signs [`transport`]
/// aligns: near ±1 for roots carried in order.
#[must_use]
pub fn root_overlaps(from: &Along, to: &Along) -> Vec<f64> {
    let (a, b) = (&from.point.ci, &to.point.ci);
    let dim = a.len() / from.point.weights.len().max(1);
    a.chunks(dim)
        .zip(b.chunks(dim))
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p * q).sum())
        .collect()
}

/// The harness's point step with the two physical columns in its three's
/// place.
#[derive(Clone, Copy)]
struct PathS;

impl Step<Run> for PathS {
    const NAME: &'static str = "path";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        <PointS as Step<Run>>::mem_budget(s, budget)
    }

    #[allow(clippy::too_many_lines, reason = "the harness's point, step by step")]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to the columns.
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block) = out.layouts.take().expect("laid out once");
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = p.weights.len();
        let rows = dim * roots;
        let manager = &view.read(EriS).manager;
        let (passes0, start) = (manager.passes(), Instant::now());
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        // H₀ at the point's orbitals.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // g_1 at root 1's RDMs, g^(01) at the pair's symmetrized transition
        // RDMs, then the Fock at the weighted RDMs, H's.
        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        // The two physical columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let gap = p.energies[1] - p.energies[0];
        out.columns = vec![
            Column {
                name: "g_1, no CI rows",
                orbital: g1.to_vec(),
                ci: vec![0.0; rows],
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
            },
        ];
        let tightest = out.columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);

        // H, H̃ and H's diagonal.
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tightest));
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());

        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = baseline(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
            out.solved.push(solved);
        }
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        for (column, solved) in out.columns.iter().zip(&out.solved) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            out.residuals.push(residual);
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `along`'s H̃ built on gpu0 and its two physical columns, g_1 with no CI
/// rows and the coupling's g^(01), solved by the baseline and checked by
/// [`unreduced`], in one plan.
///
/// # Errors
/// The bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn solve(along: &Along) -> Result<Results> {
    // The harness's `run`, with this module's step in `PointS`'s place.
    let point = &along.point;
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            point: point.clone(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(PathS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let s = &plan.bus().shared;
    let (m, nc, a) = s.point.space;
    let (n_pairs, dim) = (
        Pairs::new(m, nc, a)?.count(),
        s.alpha.count() * s.beta.count(),
    );
    let o = plan.output(PathS);
    Ok(Results {
        n_pairs,
        dim,
        build: o.build,
        columns: o.columns.clone(),
        solved: o.solved.clone(),
        residuals: o.residuals.clone(),
    })
}

/// `‖x − y‖ / ‖y‖` over two λ's orbital and CI rows together.
#[must_use]
pub fn relative(x: (&[f64], &[f64]), y: (&[f64], &[f64])) -> f64 {
    let diff: Vec<f64> = (x.0.iter().zip(y.0))
        .chain(x.1.iter().zip(y.1))
        .map(|(p, q)| p - q)
        .collect();
    let whole: Vec<f64> = y.0.iter().chain(y.1).copied().collect();
    norm(&diff) / norm(&whole)
}
