//! The DF-RHF nuclear gradient at a converged `fb-steps` run, term by
//! term, `cpp-final:src/gradient`'s `df_rhf`:
//!
//! ```text
//! dE/dR = Σ D dT + Σ D dV − Σ W dS + dE_J + dE_x + dV_nn
//! ```
//!
//! D = 2 C_occ C_occᵀ and W = 2 C_occ diag(ε_occ) C_occᵀ, on the host. The
//! host half (S, T, V, the nuclei, and later the metric's derivative at the
//! device's weights) runs on rayon while the device half, which reads the
//! fit, runs on its own thread.

use std::time::{Duration, Instant};

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::flow::Bus;
use fb_integrals_host::v_potential_en::point_charges;
use fb_basis::molecule::Molecule;
use fb_steps::{EriDims, EriStep, Run, ScfStep};
use rayon::prelude::*;

use crate::device::{Eri3, Inputs, Mem, TwoElectron, two_electron};
use crate::host;

/// Each term of the gradient, `n_atom × 3`, `[3 A + k]`, hartree/bohr.
#[derive(Clone, Debug)]
pub struct Terms {
    /// `Σ D dT`.
    pub kinetic: Vec<f64>,
    /// `Σ D dV`, the nuclei's derivative included.
    pub potential: Vec<f64>,
    /// `-Σ W dS`.
    pub overlap: Vec<f64>,
    /// `dE_J + dE_x`, the three-centre and the metric's parts of both.
    pub two_electron: Vec<f64>,
    /// `dE_J` alone, when the call split the terms.
    pub coulomb: Option<Vec<f64>>,
    /// `dE_x` alone (PySCF's `-½ dE_K`), likewise.
    pub exchange: Option<Vec<f64>>,
    /// The nuclear repulsion's.
    pub nuclear_repulsion: Vec<f64>,
    /// The sum.
    pub total: Vec<f64>,
}

/// Where the time went.
#[derive(Clone, Debug, Default)]
pub struct Timing {
    /// S, T and V's derivatives and the metric itself, on the host.
    pub host_one_electron: Duration,
    /// The device thread: staging, the fit's algebra and both `ssgeri3` passes.
    pub device: Duration,
    /// The metric's derivative at the device's two weights, on the host.
    pub host_metric: Duration,
    /// The whole call.
    pub total: Duration,
    /// The device thread's stages ([`TwoElectron::stages`]).
    pub device_stages: Vec<(&'static str, Duration)>,
    /// The aux batches B and Γ went through.
    pub batches: usize,
}

/// `D = 2 C_occ C_occᵀ` and `W = 2 C_occ diag(ε_occ) C_occᵀ`, `n²`
/// column-major each.
fn densities(c: &[f64], eps: &[f64], n: usize, nocc: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0; n * n];
    let mut w = vec![0.0; n * n];
    d.par_chunks_mut(n)
        .zip(w.par_chunks_mut(n))
        .enumerate()
        .for_each(|(j, (dj, wj))| {
            for i in 0..nocc {
                let cj = c[j + n * i];
                for m in 0..n {
                    let v = 2.0 * c[m + n * i] * cj;
                    dj[m] += v;
                    wj[m] += v * eps[i];
                }
            }
        });
    (d, w)
}

/// `a + b`, element by element.
fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// What the gradient reads of a converged run. The small things are copied
/// out; B is read where the run holds it, since a copy would double the
/// largest host array (59 GB at gly20 in cc-pVDZ-JKFIT). The run's device
/// buffers stay, and the gradient's batches size to what is left free.
pub struct Converged {
    /// The run, which holds B.
    run: Run,
    /// The molecule, bohr.
    pub molecule: Molecule,
    /// The orbital basis, placed and `primitive_normalized()`.
    pub basis: BasisSet,
    /// The aux basis, likewise.
    pub aux: BasisSet,
    /// The ERI's dimensions, whose classes lay out `b`.
    pub dims: EriDims,
    /// The orbitals, `nao²` column-major, and their energies, ascending.
    pub c: Vec<f64>,
    /// The orbital energies.
    pub epsilon: Vec<f64>,
    /// The doubly occupied orbitals.
    pub nocc: usize,
    /// The device the run's first GPU was on.
    pub physical: i32,
}

impl Converged {
    /// The converged state of `run`, whose plan ran `[eri]` and a converged
    /// closed-shell `[scf]`; `run` is kept for its B.
    ///
    /// # Errors
    /// A run with no fit, an open shell, or an SCF that did not converge.
    pub fn take(run: Run) -> Result<Converged> {
        let (molecule, basis, aux, dims, nocc, physical, c, epsilon) = {
            let shared = run.plan.bus().shared();
            let aux = shared.aux.clone().ok_or_else(|| {
                Error::config("the gradient reads the fit: give the run an [eri]")
            })?;
            if shared.dims.n_alpha != shared.dims.n_beta {
                return Err(Error::unsupported("the RHF gradient takes a closed shell"));
            }
            let scf = run.plan.output(ScfStep);
            if !scf.converged() {
                return Err(Error::numerical("the SCF did not converge"));
            }
            (
                shared.molecule.clone(),
                shared.basis.clone(),
                aux,
                shared.dims.eri.clone(),
                shared.dims.n_beta,
                shared
                    .config
                    .resources
                    .devices
                    .first()
                    .copied()
                    .unwrap_or(0),
                scf.c().to_vec(),
                scf.epsilon().to_vec(),
            )
        };
        Ok(Converged {
            run,
            molecule,
            basis,
            aux,
            dims,
            c,
            epsilon,
            nocc,
            physical,
        })
    }
}

/// The gradient at `x`, on its device. With `split`, the Coulomb and
/// exchange terms apart, at the price of a second `ssgeri3` launch per
/// batch; without, only their sum.
///
/// # Errors
/// The device half's failures.
pub fn df_rhf_gradient(x: &Converged, split: bool) -> Result<(Terms, Timing)> {
    df_rhf_gradient_batched(x, split, None, false)
}

/// [`df_rhf_gradient`] with at most `aux_rows` aux functions in each of B's
/// and Γ's batches, when given; with `two_rooms`, two rooms of each buffer
/// the copy ring writes, so a batch's copies run beside the batch before's
/// compute ([`crate::device::Inputs::two_rooms`]).
///
/// # Errors
/// The device half's failures.
pub fn df_rhf_gradient_batched(
    x: &Converged,
    split: bool,
    aux_rows: Option<usize>,
    two_rooms: bool,
) -> Result<(Terms, Timing)> {
    let eri = x.run.plan.output(EriStep);
    // B's host copy, whose resident rows' pages the SCF gives back: a run
    // whose [eri] mem_per_gpu holds a row of B leaves no whole copy.
    let b_host = eri.b().ok_or_else(|| {
        Error::unsupported(
            "B's host copy of its resident rows was given back: set [eri] mem_per_gpu to the \
             least that holds a batch, which holds no row, so the gradient can read it",
        )
    })?;
    let b_packed: &[f64] = &b_host;
    let start = Instant::now();
    let (basis, aux) = (&x.basis, &x.aux);
    let nao = basis.nao_sphe() as usize;
    let nocc = x.nocc;
    let physical = x.physical;

    let (d, w) = densities(&x.c, &x.epsilon, nao, nocc);
    let charges = point_charges(&x.molecule);

    let mut timing = Timing::default();
    let (host_part, device_part) = std::thread::scope(|s| {
        let device = s.spawn(|| -> Result<(TwoElectron, Vec<f64>, Duration)> {
            let t0 = Instant::now();
            // The metric on the host, then its factor and the fit on the GPU.
            let naux = aux.nao_sphe() as usize;
            let packed = fb_integrals_host::df_metric::metric(aux);
            let mut metric = vec![0.0; naux * naux];
            for p in 0..naux {
                for q in 0..=p {
                    let v = packed[lower_index(p, q)];
                    metric[p + naux * q] = v;
                    metric[q + naux * p] = v;
                }
            }
            let gpu = GpuResources::new(0, physical);
            let mut gpu = gpu.lock().expect("the GPU's lock");
            let budget = Mem { physical };
            let inputs = Inputs {
                basis,
                aux,
                dims: &x.dims,
                b_packed,
                metric: &metric,
                c: &x.c,
                nocc,
                d: &d,
                aux_rows,
                two_rooms,
            };
            let two = two_electron(&mut gpu, &budget, &inputs, split)?;
            Ok((two, metric, t0.elapsed()))
        });
        let t0 = Instant::now();
        let (gs, kinetic) = host::overlap_kinetic_gradient(basis, &w, &d);
        let overlap: Vec<f64> = gs.iter().map(|x| -x).collect();
        let potential = host::potential_gradient(basis, &charges, &d);
        let nuclear_repulsion = host::nuclear_repulsion_gradient(&charges);
        let host_time = t0.elapsed();
        (
            (kinetic, potential, overlap, nuclear_repulsion, host_time),
            device.join().expect("the device thread"),
        )
    });
    let (kinetic, potential, overlap, nuclear_repulsion, host_time) = host_part;
    let (two, _metric, device_time) = device_part?;
    timing.host_one_electron = host_time;
    timing.device = device_time;
    timing.device_stages = two.stages.clone();
    timing.batches = two.batches;

    let t0 = Instant::now();
    let metric_terms = host::metric_gradient(aux, &[&two.w_coulomb, &two.w_exchange]);
    timing.host_metric = t0.elapsed();
    let metric_both = sum(&metric_terms[0], &metric_terms[1]);
    let (two_electron, coulomb, exchange) = match &two.eri3 {
        Eri3::Split { coulomb, exchange } => {
            let j = sum(coulomb, &metric_terms[0]);
            let k = sum(exchange, &metric_terms[1]);
            (sum(&j, &k), Some(j), Some(k))
        }
        Eri3::Fused(both) => (sum(both, &metric_both), None, None),
    };

    let mut total = nuclear_repulsion.clone();
    for term in [&kinetic, &potential, &overlap, &two_electron] {
        total = sum(&total, term);
    }
    timing.total = start.elapsed();
    Ok((
        Terms {
            kinetic,
            potential,
            overlap,
            two_electron,
            coulomb,
            exchange,
            nuclear_repulsion,
            total,
        },
        timing,
    ))
}
