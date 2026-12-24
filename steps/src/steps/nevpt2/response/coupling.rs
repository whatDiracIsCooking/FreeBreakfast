//! `nevpt2_response`'s QD coupling's part of the `Output` ([`Coupling`],
//! [`budget`]) and of its files (`docs/nevpt2_gradient.md`, "The coupling"), beside
//! the solve's module, `nac`: `nevpt2_response.json`'s `coupling` part
//! (the pair, `pieces`, R, h_PQ's mix, ζ's pair matrix and Θ, d^CAS's and
//! d^PT2's Θ, P and u, the gaps, `max_zeta`, the solves' residuals,
//! products and tolerances, and h_PQ's Φ, z^c's largest, smallest inactive gap and
//! gate); h_PQ's Z (`nevpt2_hpq_z_orbital.npy`), z
//! (`nevpt2_hpq_z_ci.npy`), z^c (`nevpt2_hpq_inactive.npy`) and extra
//! adjoint h̄, Λ and X (`nevpt2_hpq_adjoint_h.npy`,
//! `nevpt2_hpq_adjoint_lambda.npy`, `nevpt2_hpq_adjoint_x.npy`), the
//! layouts of the state's `nevpt2_z_*`, `nevpt2_inactive.npy` and
//! `nevpt2_adjoint_*`; and d^CAS's then d^PT2's Z
//! (`nevpt2_nac_z_orbital.npy`, `count × 2`), z (`nevpt2_nac_z_ci.npy`)
//! and basis-motion matrices (`nevpt2_nac_motion.npy`, `n_ao × n_ao × 2`).

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf};
use serde::{Deserialize, Serialize};

use super::Nevpt2ResponseStep;
use super::files::{LAMBDA, RECORD};
use super::lambda::Lambda;
use super::output::Nevpt2ResponseOutput;
use crate::bus::Shared;
use crate::files::File;
use crate::registry::Entry;
use crate::steps::GPU0;
use crate::steps::densities::Nevpt2;
use crate::steps::nac::Nac;

/// h_PQ's Z and z files.
pub(super) const HPQ_Z_ORBITAL: &str = "nevpt2_hpq_z_orbital.npy";
pub(super) const HPQ_Z_CI: &str = "nevpt2_hpq_z_ci.npy";

/// A coupling's part of the answer, its own beside the QD state's: h_PQ's
/// Lagrangian ([`HPq`]), and d^CAS's and d^PT2's; with `[nac] pieces =
/// false` h_PQ's is the summed functional's, its one folded solve over
/// h_PQ's right-hand side plus (E_Q − E_P) times d^CAS + d^PT2's, and the
/// pieces' multipliers, Θ and u here are zeros, d^CAS's place holding the
/// sum's P and basis motion.
pub(crate) struct Coupling {
    /// (P, Q), bra and ket.
    pub(crate) states: (usize, usize),
    /// `[nac] pieces`: three derivative passes, else one.
    pub(crate) pieces: bool,
    /// R, H_eff's eigenvectors, column k at `k n`.
    pub(crate) eigenvectors: HeapBuf<f64>,
    /// h_PQ's Lagrangian at W^PQ, the derivative pass's first.
    pub(crate) h_pq: HPq,
    /// d^CAS's then d^PT2's Z over the packed pairs and z every root's,
    /// on gpu0.
    pub(crate) z_o: [DeviceBuf<f64>; 2],
    pub(crate) z_c: [DeviceBuf<f64>; 2],
    /// d^CAS's then d^PT2's Θ every pair r < s, and the pair coefficients
    /// P, `n²`, of `fb_mcscf::gradient::Tenants::combination`.
    pub(crate) theta: [HeapBuf<f64>; 2],
    pub(crate) pairs: [HeapBuf<f64>; 2],
    /// d^CAS's then d^PT2's u at dynamic weights, a root each, summing to
    /// 0 (`docs/nevpt2_gradient.md`, "The coupling"); zero at fixed.
    pub(crate) u: [HeapBuf<f64>; 2],
    /// d^CAS's then d^PT2's basis-motion matrix, `n_ao²` each, which the
    /// host step contracts with the overlap's half derivative.
    pub(crate) motion: HeapBuf<f64>,
    pub(crate) report: CouplingReport,
}

/// h_PQ's Lagrangian as the derivative pass takes it, in the state's
/// layouts ([`super::Nevpt2ResponseOutput`]'s and [`super::qd::Qd`]'s): Z
/// over the packed pairs and z every root's on gpu0; on the host z^c, the
/// extra adjoint h̄, Λ and X, the mix ρ^PQ (with dynamic weights ρ^PQ + q
/// + u, summing to 0), ζ's pair matrix and Θ every pair r < s.
pub(crate) struct HPq {
    pub(crate) z_o: DeviceBuf<f64>,
    pub(crate) z_c: DeviceBuf<f64>,
    pub(crate) zc: HeapBuf<f64>,
    pub(crate) h_bar: HeapBuf<f64>,
    pub(crate) lambda: Lambda,
    pub(crate) x: HeapBuf<f64>,
    pub(crate) mix: HeapBuf<f64>,
    pub(crate) pairs: HeapBuf<f64>,
    pub(crate) theta: HeapBuf<f64>,
}

impl HPq {
    /// The extra MO adjoint (h̄, Λ, X), as
    /// [`super::Nevpt2ResponseOutput::adjoint`]'s.
    pub(crate) fn adjoint(&self) -> fb_mcscf::gradient::MoAdjoint<'_> {
        fb_mcscf::gradient::MoAdjoint {
            h_bar: &self.h_bar,
            lambda: self.lambda.read(),
            x: &self.x,
        }
    }
}

/// A coupling's scalars.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct CouplingReport {
    /// E_Q − E_P, H_eff's eigenvalues.
    pub(crate) ediff: f64,
    /// |E_Q − E_P|.
    pub(crate) heff_gap: f64,
    /// The smallest gap of two CASSCF roots T^PQ couples.
    pub(crate) root_gap: f64,
    /// h_PQ's largest |ζ_sr|.
    pub(crate) max_zeta: f64,
    /// h_PQ's, d^CAS's and d^PT2's unreduced residuals, products and
    /// tolerances; with `[nac] pieces = false` h_PQ's are the one folded
    /// solve's, the others zero. A record without `tolerances` is one
    /// written before the fold, and a load refuses it.
    pub(crate) residuals: [f64; 3],
    pub(crate) products: [usize; 3],
    pub(crate) tolerances: [f64; 3],
    /// h_PQ's Φ = ⟨z^c, f⟩, its largest |z^c_pq|, the smallest inactive
    /// |ε_p − ε_q| and its gate's six blocks: beside a state's solve the
    /// record's top level holds the state's, and these h_PQ's.
    #[serde(default)]
    pub(crate) phi: f64,
    #[serde(default)]
    pub(crate) max_zc: f64,
    #[serde(default)]
    pub(crate) min_inactive_gap: f64,
    #[serde(default)]
    pub(crate) asymmetry: [f64; 6],
}

/// The coupling's part of the `Output` where [`super::nac::states`] has a pair, over
/// `roots` roots of CI vectors `dim` long, `count` packed pairs and `q` aux
/// functions.
pub(super) fn budget(
    shared: &Shared,
    budget: &Budget<'_>,
    (roots, dim, count, q): (usize, usize, usize, usize),
) -> Option<Coupling> {
    let n = shared.dims.n_ao;
    let pairs = roots * (roots - 1) / 2;
    super::nac::states(&shared.config).map(|states| Coupling {
        states,
        pieces: shared.options::<Nac<Nevpt2>>().pieces,
        eigenvectors: budget.heap(roots * roots),
        h_pq: HPq {
            z_o: budget.device(GPU0, count),
            z_c: budget.device(GPU0, roots * dim),
            zc: budget.heap(n * n),
            h_bar: budget.heap(n * n),
            lambda: Lambda::budget(budget, (q, n)),
            x: budget.heap(n * n),
            mix: budget.heap(roots),
            pairs: budget.heap(roots * roots),
            theta: budget.heap(pairs),
        },
        z_o: [(); 2].map(|()| budget.device(GPU0, count)),
        z_c: [(); 2].map(|()| budget.device(GPU0, roots * dim)),
        theta: [(); 2].map(|()| budget.heap(pairs)),
        pairs: [(); 2].map(|()| budget.heap(roots * roots)),
        u: [(); 2].map(|()| budget.heap(roots)),
        motion: budget.heap(2 * n * n),
        report: CouplingReport::default(),
    })
}

/// The coupling's part of `out`, which its files are declared beside.
///
/// # Panics
/// With none: a file list declares them only where the config has one.
pub(super) fn of(out: &Nevpt2ResponseOutput) -> &Coupling {
    out.coupling.as_ref().expect("a coupling's files")
}

/// [`of`], to load into.
///
/// # Panics
/// As [`of`]'s.
pub(super) fn of_mut(out: &mut Nevpt2ResponseOutput) -> &mut Coupling {
    out.coupling.as_mut().expect("a coupling's files")
}

/// A coupling's part of the record.
#[derive(Serialize, Deserialize)]
pub(super) struct CouplingRecord {
    states: [usize; 2],
    pieces: bool,
    eigenvectors: Vec<f64>,
    /// h_PQ's mix, ζ's pair matrix and Θ.
    numerator: [Vec<f64>; 3],
    theta: [Vec<f64>; 2],
    pairs: [Vec<f64>; 2],
    u: [Vec<f64>; 2],
    #[serde(flatten)]
    report: CouplingReport,
}

/// `k`'s part of `nevpt2_response.json`.
pub(super) fn record(k: &Coupling) -> CouplingRecord {
    CouplingRecord {
        states: [k.states.0, k.states.1],
        pieces: k.pieces,
        eigenvectors: k.eigenvectors.to_vec(),
        numerator: [&k.h_pq.mix, &k.h_pq.pairs, &k.h_pq.theta].map(|v| v.to_vec()),
        theta: k.theta.each_ref().map(|t| t.to_vec()),
        pairs: k.pairs.each_ref().map(|p| p.to_vec()),
        u: k.u.each_ref().map(|u| u.to_vec()),
        report: k.report,
    }
}

/// The record's coupling part `got` read back into `into`, the config's.
///
/// # Errors
/// `InvalidConfig` naming the step's table and the file where it is
/// another pair, at another `pieces`, over another count of roots, or
/// none where the config has one, or the other way round.
pub(super) fn read_back(got: Option<CouplingRecord>, into: Option<&mut Coupling>) -> Status {
    let shape = |states: [usize; 2], pieces: bool, n: usize| (states, pieces, n);
    let have = (got.as_ref()).map(|g| shape(g.states, g.pieces, g.eigenvectors.len()));
    let want =
        (into.as_ref()).map(|k| shape([k.states.0, k.states.1], k.pieces, k.eigenvectors.len()));
    let lengths = got.as_ref().zip(into.as_ref()).is_none_or(|(g, k)| {
        let h = [&k.h_pq.mix, &k.h_pq.pairs, &k.h_pq.theta];
        (0..3).all(|i| g.numerator[i].len() == h[i].len())
            && (0..2).all(|i| {
                g.theta[i].len() == k.theta[i].len()
                    && g.pairs[i].len() == k.pairs[i].len()
                    && g.u[i].len() == k.u[i].len()
            })
    });
    if have != want || !lengths {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is the coupling {have:?} (states, pieces, R's length), \
             not the config's {want:?}",
            Nevpt2ResponseStep::TABLE
        )));
    }
    if let (Some(g), Some(k)) = (got, into) {
        k.eigenvectors.copy_from_slice(&g.eigenvectors);
        let h = [&mut k.h_pq.mix, &mut k.h_pq.pairs, &mut k.h_pq.theta];
        for (to, from) in h.into_iter().zip(&g.numerator) {
            to.copy_from_slice(from);
        }
        for i in 0..2 {
            k.theta[i].copy_from_slice(&g.theta[i]);
            k.pairs[i].copy_from_slice(&g.pairs[i]);
            k.u[i].copy_from_slice(&g.u[i]);
        }
        k.report = g.report;
    }
    Ok(())
}

/// The coupling's line of the step's report.
pub(super) fn line(k: &Coupling) -> String {
    let r = &k.report;
    format!(
        "nevpt2_response: the coupling <{}|d{}>, E_Q − E_P {:.6e}, root gap {:.3e}; {} at \
         {:.3e} in {} products; h_PQ's max |z^c| {:.3e}, min inactive gap {:.3e}, Φ {:.3e}, \
         gate's blocks {:?}",
        k.states.0,
        k.states.1,
        r.ediff,
        r.root_gap,
        if k.pieces {
            "h_PQ's, d^CAS's and d^PT2's Z-vectors, apart,"
        } else {
            "h_PQ's Z-vector folded with d^CAS + d^PT2's,"
        },
        r.residuals.iter().fold(0.0_f64, |m, x| m.max(*x)),
        r.products.iter().sum::<usize>(),
        r.max_zc,
        r.min_inactive_gap,
        r.phi,
        r.asymmetry,
    )
}

/// The coupling's arrays at `count` packed pairs, CI vectors `dim` long
/// over the roots, `n` orbitals and `q` aux functions (the module doc).
pub(super) fn files(
    (count, dim, n, q): (usize, usize, usize, usize),
) -> [File<Nevpt2ResponseOutput>; 9] {
    [
        File::device(
            HPQ_Z_ORBITAL,
            Vec::from([count]),
            |out| std::slice::from_ref(&of(out).h_pq.z_o),
            |out| std::slice::from_mut(&mut of_mut(out).h_pq.z_o),
        ),
        File::device(
            HPQ_Z_CI,
            Vec::from([dim]),
            |out| std::slice::from_ref(&of(out).h_pq.z_c),
            |out| std::slice::from_mut(&mut of_mut(out).h_pq.z_c),
        ),
        File::host(
            "nevpt2_hpq_inactive.npy",
            Vec::from([n, n]),
            false,
            (|out| &of(out).h_pq.zc, |out| &mut of_mut(out).h_pq.zc),
        ),
        File::host(
            "nevpt2_hpq_adjoint_h.npy",
            Vec::from([n, n]),
            false,
            (|out| &of(out).h_pq.h_bar, |out| &mut of_mut(out).h_pq.h_bar),
        ),
        File::rows(
            LAMBDA[1],
            Vec::from([q, n, n]),
            q * n,
            (
                |out| of(out).h_pq.lambda.runs().collect(),
                |out| of_mut(out).h_pq.lambda.runs_mut().collect(),
            ),
        ),
        File::host(
            "nevpt2_hpq_adjoint_x.npy",
            Vec::from([n, n]),
            false,
            (|out| &of(out).h_pq.x, |out| &mut of_mut(out).h_pq.x),
        ),
        File::device_columns(
            "nevpt2_nac_z_orbital.npy",
            Vec::from([count, 2]),
            |out| &of(out).z_o[..],
            |out| &mut of_mut(out).z_o[..],
        ),
        File::device_columns(
            "nevpt2_nac_z_ci.npy",
            Vec::from([dim, 2]),
            |out| &of(out).z_c[..],
            |out| &mut of_mut(out).z_c[..],
        ),
        File::host(
            "nevpt2_nac_motion.npy",
            Vec::from([n, n, 2]),
            false,
            (|out| &of(out).motion, |out| &mut of_mut(out).motion),
        ),
    ]
}
