//! `[nac]`, the table of `casscf_nac` (`docs/casscf_gradient.md`,
//! "Config"), and what its pair gives the two steps the coupling shares
//! with the gradient: the plan's pair ([`pair`]), which makes
//! `casscf_response` and `DfGradient<Casscf>` build the numerator's
//! functional, and the gap the numerator is divided by ([`gap`]), in a
//! module of its own beside the steps, which would pass their length's
//! cap with it.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use super::nac::CasscfNacStep;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::nevpt2::Nevpt2Step;

/// `[nac]`: the coupling between two roots of a `[casscf]` state average,
/// at fixed weights or dynamic ones (`docs/casscf_gradient.md`, "Dynamic
/// weights"), PySCF's `nac.sacasscf` options of the same names
/// (`docs/casscf_gradient.md`, "Config"). Beside `[casscf]` it plans the
/// coupling's chain, `casscf_response`, `DfGradient<Casscf>` and
/// `casscf_nac`; under any other method it is refused as a property the
/// method has none of. Setup refuses, `InvalidConfig` naming the key, a
/// missing `states`, a bra equal to its ket or a root past the last, a
/// `[casscf] nroots` under two, and `[gradient]` beside it, which would
/// plan the shared steps' other functional; beside `[nevpt2]
/// quasi_degenerate` the same, its states QD states, one a root (`[nevpt2]`
/// refuses `[nac]` over a `[casci]` and without `quasi_degenerate`).
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CasscfNacStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let text = format!("{base}[nac]\nstates = [1, 0]\nuse_etfs = true\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// let nac = config.options::<CasscfNacStep>();
/// assert_eq!((nac.states, nac.mult_ediff, nac.use_etfs), (Some([1, 0]), false, true));
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct NacTable {
    /// `[I, J]`, the bra and the ket, 0-based roots of `[casscf]`:
    /// d_IJ = ⟨I|∂J/∂R⟩, PySCF's `kernel(state=(I, J))`. Required.
    pub states: Option<[usize; 2]>,
    /// The total times the gap E_J − E_I: `h_IJ + (E_J − E_I) d^CSF`, or
    /// `h_IJ` with `use_etfs`. Default false.
    pub mult_ediff: bool,
    /// Electron-translation factors: the CSF term dropped. Default false.
    pub use_etfs: bool,
    /// Beside `[nevpt2] quasi_degenerate`, h_PQ, d^CAS, d^PT2 and their
    /// CSF part reported beside the total, three derivative passes; false,
    /// one pass over their sum (`docs/nevpt2_gradient.md`, "Config").
    /// Under `[casscf]` alone it is refused, naming the key. Default false.
    pub pieces: bool,
    /// Whether the `casscf_nac` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `casscf_nac` step writes its files at its end,
    /// `nac.json` and `nac.npy`; absent, the step's default, true
    /// ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for NacTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Beside `[casscf]`, `[nevpt2]`'s QD among it: `[gradient]` refused, then `[casscf] nroots`
    /// under two, and `states` missing,
    /// equal or past the last root, each naming the key. Under any other
    /// method the plan refuses the table.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !config.written::<CasscfNacStep>() || !config.written::<CasscfStep>() {
            return Ok(());
        }
        let at = config.tables.at(CasscfNacStep::TABLE).unwrap_or_default();
        // Beside `[nevpt2] quasi_degenerate` the states are QD states, one
        // a `[casscf]` root.
        let (method, states) = match config.written::<Nevpt2Step>() {
            true => ("[nevpt2]", "QD states of [nevpt2], one a [casscf] root"),
            false => ("[casscf]", "roots of [casscf]"),
        };
        if config.written::<Gradient<Scf>>() {
            return Err(Error::config(format!(
                "{at}: [nac] beside [gradient]: a run under {method} plans the gradient of a \
                 state or the coupling of two, not both; remove one"
            )));
        }
        if self.pieces && !config.written::<Nevpt2Step>() {
            return Err(Error::config(format!(
                "{at}: [nac] pieces = true under [casscf] alone: the pieces are the QD-NEVPT2 \
                 coupling's, beside [nevpt2] quasi_degenerate"
            )));
        }
        let casscf = config.options::<CasscfStep>();
        if casscf.nroots < 2 {
            return Err(Error::config(format!(
                "{at}: [nac] under [casscf] nroots = {}: a coupling is between two roots of a \
                 state average",
                casscf.nroots
            )));
        }
        let Some([bra, ket]) = self.states else {
            return Err(Error::config(format!(
                "{at}: [nac] states is required: [I, J], the bra and the ket, 0-based {states}"
            )));
        };
        if bra == ket {
            return Err(Error::config(format!(
                "{at}: [nac] states = [{bra}, {ket}]: the bra and the ket are one state"
            )));
        }
        if bra.max(ket) >= casscf.nroots {
            return Err(Error::config(format!(
                "{at}: [nac] states = [{bra}, {ket}]: past the last of the {} {states}, \
                 0-based",
                casscf.nroots
            )));
        }
        Ok(())
    }
}

/// The pair `[nac] states` names where `[nac]` is written under
/// `[casscf]` alone: the coupling's plan, whose `casscf_response` and
/// `DfGradient<Casscf>` build the numerator's functional in place of a
/// root's. Beside `[nevpt2]` none: that coupling's functionals are
/// `nevpt2_response`'s.
pub(super) fn pair(config: &Config) -> Option<(usize, usize)> {
    let states = config.options::<CasscfNacStep>().states;
    let casscf = config.written::<CasscfNacStep>() && !config.written::<Nevpt2Step>();
    (states.filter(|_| casscf)).map(|[bra, ket]| (bra, ket))
}

/// The smallest gap, hartree, h_IJ is divided by.
const SMALLEST_GAP: f64 = 1e-10;

/// The gap E_J − E_I between the pair's roots in `energies`.
///
/// # Errors
/// `Unsupported` for a gap under 1e-10 hartree without `[nac]
/// mult_ediff`, naming the keys.
pub(super) fn gap(config: &Config, energies: &[f64], (bra, ket): (usize, usize)) -> Result<f64> {
    let gap = energies[ket] - energies[bra];
    if !config.options::<CasscfNacStep>().mult_ediff && gap.abs() < SMALLEST_GAP {
        return Err(Error::unsupported(format!(
            "[nac] states = [{bra}, {ket}]: the roots are {gap:e} hartree apart, under \
             {SMALLEST_GAP:e}, and h_IJ is divided by the gap; set [nac] mult_ediff = true"
        )));
    }
    Ok(gap)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use fb_core::error_handling::ErrorKind;

    use super::gap;
    use crate::bus::Config;

    /// A gap under 1e-10 hartree, `Unsupported` naming `[nac]
    /// mult_ediff`, and taken under it; a gap past it, either sign, taken
    /// as E_J − E_I.
    #[test]
    fn a_gap_under_the_floor_is_refused_without_mult_ediff() {
        let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 4\nnelecas = 4\n\
                    nroots = 2\n[nac]\nstates = [0, 1]\n";
        let config = Config::parse(base, Path::new(".")).unwrap();
        let error = gap(&config, &[-1.0, -1.0 + 5e-11], (0, 1)).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(error.message.contains("[nac] mult_ediff"), "{error}");
        assert_eq!(gap(&config, &[-1.0, -1.25], (0, 1)).unwrap(), -0.25);
        assert_eq!(gap(&config, &[-1.0, -1.25], (1, 0)).unwrap(), 0.25);
        let config = Config::parse(&format!("{base}mult_ediff = true\n"), Path::new(".")).unwrap();
        assert_eq!(gap(&config, &[-1.0, -1.0], (0, 1)).unwrap(), 0.0);
    }
}
