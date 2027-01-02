//! A converged PC-QD-NEVPT2 state at a state average, as the run that made
//! today's Hessian left it in its files: `directions/state.rs` over every
//! root, with the QD state's W.

use std::ops::Range;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_hessian_levers::{Fit, Reference};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian::Coordinates;

/// `nevpt2_hessian_parts.npy`'s blocks, and this prototype's among them:
/// the product's, τκ, κκ and the κ_oo rows.
const PARTS: usize = 13;
pub const MINE: Range<usize> = 3..7;
/// PC's degenerate pairs', #7909's.
const DEGENERATE: usize = 7;

/// What the product and the rotation terms are taken from, on the host.
pub struct State {
    pub fit: Fit,
    pub f: Functional,
    pub sets: (StringSet, StringSet),
    pub n_atom: usize,
    /// The averaged roots' weights, equal, and their energies.
    pub weights: Vec<f64>,
    pub energies: Vec<f64>,
    /// W = R_P R_Pᵀ of the QD state P, `n_roots²`.
    pub w: Vec<f64>,
    /// C, `n_ao × n_mo`, h over the AOs, and every root in turn.
    pub c: Vec<f64>,
    pub h: Vec<f64>,
    pub vectors: Vec<f64>,
    /// The QD state's z^c, and its Lagrangian's MO adjoint h̄ and Λ.
    pub zc: Vec<f64>,
    pub h_bar: Vec<f64>,
    pub lambda: Vec<f64>,
    /// The CP columns of the Cartesians, λ_o and λ_c, every root's ξ.
    pub lambda_o: Vec<f64>,
    pub lambda_c: Vec<f64>,
    /// S^x, h^x and M¹.
    pub s_x: Vec<f64>,
    pub h_x: Vec<f64>,
    pub m1: Vec<f64>,
    pub q: Coordinates,
    /// `[hessian] pc_floor`.
    pub floor: f64,
}

/// Today's Hessian and its parts this prototype makes again, Cartesian,
/// `n_x × n_x` column-major.
pub struct Today {
    pub hessian: Vec<f64>,
    pub parts: [Vec<f64>; 4],
}

impl Today {
    /// # Errors
    /// A file's; `Numerical` where a degenerate pair has a part.
    pub fn new(reference: &Reference) -> Result<Today> {
        let hessian = reference.array("hessian.npy")?;
        let n = hessian.len();
        let all = reference.array("nevpt2_hessian_parts.npy")?;
        if all.len() != PARTS * n {
            return Err(Error::numerical(format!(
                "nevpt2_hessian_parts.npy: {} doubles of {PARTS} blocks of {n}",
                all.len()
            )));
        }
        // The first axis, the part, is fastest.
        let part = |p: usize| -> Vec<f64> { all.iter().skip(p).step_by(PARTS).copied().collect() };
        if part(DEGENERATE).iter().any(|&v| v != 0.0) {
            return Err(Error::numerical(
                "a degenerate inactive pair has a part, which #7909 takes",
            ));
        }
        Ok(Today {
            hessian,
            parts: MINE.map(part).collect::<Vec<_>>().try_into().expect("four"),
        })
    }
}

impl State {
    /// `reference`'s in the Cartesians.
    ///
    /// # Errors
    /// A file's; `InvalidConfig` at one root or at unequal weights, whose
    /// rotations the CP solve takes and this state does not hold.
    pub fn new(reference: &Reference) -> Result<State> {
        let active = (reference.active.as_ref())
            .ok_or_else(|| Error::config("the reference holds no CASSCF"))?;
        let weights = active.weights.clone();
        if weights.len() < 2 || weights.iter().any(|w| *w != weights[0]) {
            return Err(Error::config(format!(
                "a state average at equal weights, not {weights:?}"
            )));
        }
        let record = reference.dir.join("hessian.json");
        let w = std::fs::read_to_string(&record)
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .and_then(|r| {
                let w = r["w"].as_array()?;
                w.iter()
                    .map(serde_json::Value::as_f64)
                    .collect::<Option<Vec<f64>>>()
            })
            .filter(|w| w.len() == weights.len().pow(2))
            .ok_or_else(|| Error::io(format!("{}: no W of a QD state", record.display())))?;
        let fit = Fit::new(reference);
        let (n, q) = (reference.n_ao, fit.dims.n_aux);
        let n_atom = reference.molecule.natoms() as usize;
        let x = 3 * n_atom;
        let (mut s_x, mut h_x, mut v_x) = (
            vec![0.0; x * n * n],
            vec![0.0; x * n * n],
            vec![0.0; x * n * n],
        );
        overlap_derivative_into(&reference.basis, 0..n_atom, &mut s_x);
        kinetic_derivative_into(&reference.basis, 0..n_atom, &mut h_x);
        let charges = point_charges(&reference.molecule);
        potential_en_derivative_into(&reference.basis, &charges, 0..n_atom, &mut v_x);
        h_x.iter_mut().zip(&v_x).for_each(|(t, v)| *t += v);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&reference.aux, &mut m1);
        // The field's three columns come after the Cartesians'.
        let cartesian = |file: &str| -> Result<Vec<f64>> {
            let mut all = reference.array(file)?;
            all.truncate(all.len() / (x + 3) * x);
            Ok(all)
        };
        let f = Functional {
            counts: Counts {
                aux: q,
                core: active.n_core,
                act: active.n_act,
                virt: n - active.n_core - active.n_act,
            },
            frozen: 0,
            electrons: active.electrons.0 + active.electrons.1,
            tile_bytes: TILE_BYTES,
        };
        Ok(State {
            f,
            sets: (
                StringSet::new(active.n_act, active.electrons.0)?,
                StringSet::new(active.n_act, active.electrons.1)?,
            ),
            n_atom,
            c: active.c.clone(),
            h: reference.core_hamiltonian(),
            vectors: active.ci.clone(),
            energies: active.energies.clone(),
            weights,
            w,
            zc: reference.array("nevpt2_inactive.npy")?,
            h_bar: reference.array("nevpt2_adjoint_h.npy")?,
            lambda: reference.array("nevpt2_adjoint_lambda.npy")?,
            lambda_o: cartesian("casscf_lambda_orbital.npy")?,
            lambda_c: cartesian("casscf_lambda_ci.npy")?,
            s_x,
            h_x,
            m1,
            q: Coordinates::cartesian(x),
            floor: 1e-10,
            fit,
        })
    }

    #[must_use]
    pub fn n_x(&self) -> usize {
        3 * self.n_atom
    }
}
