//! The DF-RHF nuclear gradient at a converged `fb-steps` run, term by
//! term, `src/gradient`'s `df_rhf`:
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
use fb_molecule::Molecule;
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
    /// The device thread: staging, the fit's algebra and both `geri3` passes.
    pub device: Duration,
    /// The metric's derivative at the device's two weights, on the host.
    pub host_metric: Duration,
    /// The whole call.
    pub total: Duration,
    /// The device thread's stages ([`TwoElectron::stages`]).
    pub device_stages: Vec<(&'static str, Duration)>,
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

/// What the gradient reads of a converged run, copied out of it so the run
/// (its device buffers above all, the ERI's among them) can be dropped
/// first: the card is the gradient's.
pub struct Converged {
    /// The molecule, bohr.
    pub molecule: Molecule,
    /// The orbital basis, placed and `primitive_normalized()`.
    pub basis: BasisSet,
    /// The aux basis, likewise.
    pub aux: BasisSet,
    /// The ERI's dimensions, whose classes lay out `b`.
    pub dims: EriDims,
    /// B, `naux` rows of `n_col` pair columns.
    pub b: Vec<f64>,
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
    /// closed-shell `[scf]`; `run` is dropped.
    ///
    /// # Errors
    /// A run with no fit, an open shell, or an SCF that did not converge.
    pub fn take(run: Run) -> Result<Converged> {
        let shared = run.plan.bus().shared();
        let aux = shared
            .aux
            .clone()
            .ok_or_else(|| Error::config("the gradient reads the fit: give the run an [eri]"))?;
        if shared.dims.n_alpha != shared.dims.n_beta {
            return Err(Error::unsupported("the RHF gradient takes a closed shell"));
        }
        let scf = run.plan.output(ScfStep);
        if !scf.converged() {
            return Err(Error::numerical("the SCF did not converge"));
        }
        let eri = run.plan.output(EriStep);
        Ok(Converged {
            molecule: shared.molecule.clone(),
            basis: shared.basis.clone(),
            aux,
            dims: shared.dims.eri.clone(),
            b: eri.b().to_vec(),
            c: scf.c().to_vec(),
            epsilon: scf.epsilon().to_vec(),
            nocc: shared.dims.n_beta,
            physical: shared
                .config
                .resources
                .devices
                .first()
                .copied()
                .unwrap_or(0),
        })
    }
}

/// The gradient at `x`, on its device. With `split`, the Coulomb and
/// exchange terms apart, at the price of a second `geri3` pass (about half
/// the device's time); without, only their sum.
///
/// # Errors
/// The device half's failures.
pub fn df_rhf_gradient(x: &Converged, split: bool) -> Result<(Terms, Timing)> {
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
                b_packed: &x.b,
                metric: &metric,
                c: &x.c,
                nocc,
                d: &d,
            };
            let two = two_electron(&mut gpu, &budget, &inputs, split)?;
            Ok((two, metric, t0.elapsed()))
        });
        let t0 = Instant::now();
        let d_cart = host::to_cartesian(basis, &d);
        let w_cart = host::to_cartesian(basis, &w);
        let (gs, kinetic) = host::overlap_kinetic_gradient(basis, &w_cart, &d_cart);
        let overlap: Vec<f64> = gs.iter().map(|x| -x).collect();
        let potential = host::potential_gradient(basis, &charges, &d_cart);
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

    let t0 = Instant::now();
    let wj = host::to_cartesian(aux, &two.w_coulomb);
    let wk = host::to_cartesian(aux, &two.w_exchange);
    let metric_terms = host::metric_gradient(aux, &[&wj, &wk]);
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
