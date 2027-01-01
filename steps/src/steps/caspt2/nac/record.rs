//! `Nac<Caspt2>`'s part of [`NacOutput`] and its `nac.json`, both ways (the
//! step's "Its files", `docs/step_files.md`).

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::HeapBuf;
use serde::{Deserialize, Serialize};

use crate::bus::Shared;
use crate::files::read_back;
use crate::steps::Entry;
use crate::steps::caspt2::options::Multistate;
use crate::steps::densities::Caspt2;
use crate::steps::nac::{Nac, NacOutput, RECORD, rows};

/// CASPT2's part of [`NacOutput`], `Nac<Caspt2>`'s: the coupling of two
/// multistate states (`docs/caspt2_gradient.md`, "The coupling"), `n_atom × 3` at `3 A + k`,
/// bohr⁻¹,
///
/// ```text
/// d_PQ = h_PQ / (E_Q − E_P) + d^CAS + d^XMS + d^PT2
/// ```
///
/// by [`fb_mrpt::caspt2::nac::coupling`], d^CAS and d^PT2 with their
/// basis motion's CSF term. The output's total is by `[nac] mult_ediff` and
/// `use_etfs`; this is, with `[nac] pieces`, the four apart, H_eff's
/// spectrum, U, the gaps and the solves' residuals, which `nac.json`
/// records.
pub struct Caspt2NacRecord {
    /// With `pieces` h_PQ, d^CAS, d^XMS and d^PT2, `3 n_atom` each; else
    /// empty.
    pub(super) pieces: HeapBuf<f64>,
    pub(super) eigenvalues: HeapBuf<f64>,
    pub(super) eigenvectors: HeapBuf<f64>,
    pub(super) rotation: HeapBuf<f64>,
    /// Of XDW and RMS ω, state I's weights in row I; else empty.
    pub(super) omega: HeapBuf<f64>,
    /// With dynamic weights the converged weights, and the four functionals'
    /// mixes in `pieces`' order, a root each; else empty.
    pub(super) weights: HeapBuf<f64>,
    pub(super) mix: HeapBuf<f64>,
    pub(super) record: Scalars,
}

/// What `nac.json` holds beside the arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Scalars {
    pub(super) states: [usize; 2],
    pub(super) multistate: Multistate,
    /// XDW's ζ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) zeta: Option<f64>,
    pub(super) shift: f64,
    pub(super) imaginary_shift: f64,
    pub(super) mult_ediff: bool,
    pub(super) use_etfs: bool,
    pub(super) pieces: bool,
    pub(super) ediff: f64,
    pub(super) heff_gap: f64,
    pub(super) root_gap: Option<f64>,
    pub(super) max_zeta: f64,
    pub(super) residuals: [f64; 4],
    pub(super) products: [usize; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) dynamic_weights_beta: Option<f64>,
}

impl Caspt2NacRecord {
    /// With `[nac] pieces`, h_PQ (hartree/bohr), d^CAS, d^XMS and d^PT2
    /// (bohr⁻¹), the second and the last with their CSF terms; none
    /// otherwise.
    #[must_use]
    pub fn pieces(&self) -> Option<[&[f64]; 4]> {
        let len = self.pieces.len() / 4;
        (len > 0).then(|| std::array::from_fn(|k| &self.pieces[k * len..(k + 1) * len]))
    }

    /// H_eff's eigenvalues, hartree, ascending.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// R, H_eff's eigenvectors over the rotated states, R_IP at `I n + P`.
    #[must_use]
    pub fn eigenvectors(&self) -> &[f64] {
        &self.eigenvectors
    }

    /// U, the rotated states over the CASSCF's roots, U_JI at `J n + I`.
    #[must_use]
    pub fn rotation(&self) -> &[f64] {
        &self.rotation
    }

    /// The smallest gap of two CASSCF roots a term divides by, hartree;
    /// none where no term does, the folded coupling at equal weights.
    #[must_use]
    pub fn root_gap(&self) -> Option<f64> {
        self.record.root_gap
    }

    /// h_PQ's, d^CAS's, d^XMS's and d^PT2's true residuals; without
    /// `pieces` the one solve's and zeros.
    #[must_use]
    pub fn residuals(&self) -> [f64; 4] {
        self.record.residuals
    }
}

/// `nac.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    #[serde(flatten)]
    scalars: Scalars,
    eigenvalues: Vec<f64>,
    eigenvectors: Vec<f64>,
    rotation: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    omega: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    numerator: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    cas: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    xms: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pt2: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    csf: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mix: Vec<Vec<f64>>,
}

/// `nac.json` from `out`.
pub(super) fn coupling_record(out: &NacOutput, _: &Shared) -> serde_json::Value {
    let Some(n) = &out.caspt2 else {
        return serde_json::Value::Null;
    };
    let pieces = n.pieces();
    let piece = |k: usize| pieces.map_or_else(Vec::new, |p| rows(p[k]));
    let record = Record {
        scalars: n.record,
        eigenvalues: n.eigenvalues.to_vec(),
        eigenvectors: n.eigenvectors.to_vec(),
        rotation: n.rotation.to_vec(),
        omega: (n.omega.chunks(n.eigenvalues.len().max(1)))
            .map(<[f64]>::to_vec)
            .collect(),
        numerator: piece(0),
        cas: piece(1),
        xms: piece(2),
        pt2: piece(3),
        csf: pieces.map_or_else(Vec::new, |_| rows(&out.csf)),
        weights: n.weights.to_vec(),
        mix: (n.mix.chunks(n.weights.len().max(1)))
            .map(<[f64]>::to_vec)
            .collect(),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nac.json` read back into `out`: refused, `InvalidConfig` naming the
/// table and the file, for another pair, form, ζ, shift, options or β, over
/// another count of roots or atoms.
pub(super) fn set_coupling_record(
    out: &mut NacOutput,
    _: &Shared,
    value: serde_json::Value,
) -> Status {
    let r: Record = read_back::<Nac<Caspt2>, _>(RECORD, value)?;
    let Some(n) = out.caspt2.as_mut() else {
        return Ok(());
    };
    let of = |s: &Scalars| {
        let options = (s.mult_ediff, s.use_etfs, s.pieces, s.dynamic_weights_beta);
        let shifts = (s.shift, s.imaginary_shift);
        (s.states, (s.multistate, s.zeta), shifts, options)
    };
    let len = out.total.len();
    let atoms = if n.record.pieces { len / 3 } else { 0 };
    let omega = r.omega.concat();
    let pieces = [&r.numerator, &r.cas, &r.xms, &r.pt2];
    if of(&r.scalars) != of(&n.record)
        || r.eigenvalues.len() != n.eigenvalues.len()
        || r.eigenvectors.len() != n.eigenvectors.len()
        || r.rotation.len() != n.rotation.len()
        || omega.len() != n.omega.len()
        || r.weights.len() != n.weights.len()
        || r.mix.len() * n.weights.len() != n.mix.len()
        || r.mix.iter().any(|mix| mix.len() != n.weights.len())
        || pieces.iter().any(|piece| piece.len() != atoms)
        || r.csf.len() != atoms
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {:?} (states, (multistate, zeta), (shift, \
             imaginary_shift), (mult_ediff, use_etfs, pieces, dynamic_weights_beta)) over {} roots, not the run's \
             {:?} over {}",
            Nac::<Caspt2>::TABLE,
            of(&r.scalars),
            r.eigenvalues.len(),
            of(&n.record),
            n.eigenvalues.len()
        )));
    }
    n.record = r.scalars;
    n.eigenvalues.copy_from_slice(&r.eigenvalues);
    n.eigenvectors.copy_from_slice(&r.eigenvectors);
    n.rotation.copy_from_slice(&r.rotation);
    n.omega.copy_from_slice(&omega);
    n.weights.copy_from_slice(&r.weights);
    let mixes = n.mix.chunks_mut(n.weights.len().max(1)).zip(&r.mix);
    mixes.for_each(|(to, from)| to.copy_from_slice(from));
    if atoms > 0 {
        for (to, piece) in n.pieces.chunks_exact_mut(len).zip(pieces) {
            to.copy_from_slice(piece.as_flattened());
        }
        out.csf.copy_from_slice(r.csf.as_flattened());
    }
    Ok(())
}
