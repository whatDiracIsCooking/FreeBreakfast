//! What `[nac]`'s pair gives the two steps the CASSCF's coupling shares
//! with the gradient (`docs/casscf_gradient.md`, "Config"): the plan's
//! pair ([`pair`]), which makes `casscf_response` and `DfGradient<Casscf>`
//! build the numerator's functional, and the gap the numerator is divided
//! by ([`gap`]), in a module of its own beside the steps, which would pass
//! their length's cap with it.

use fb_core::error_handling::{Error, Result};

use crate::bus::Config;
use crate::steps::densities::Casscf;
use crate::steps::nac::Nac;
use crate::steps::nevpt2::Nevpt2Step;

/// The pair `[nac] states` names where `[nac]` is written under
/// `[casscf]` alone: the coupling's plan, whose `casscf_response` and
/// `DfGradient<Casscf>` build the numerator's functional in place of a
/// root's. Beside `[nevpt2]` none: that coupling's functionals are
/// `nevpt2_response`'s.
pub(super) fn pair(config: &Config) -> Option<(usize, usize)> {
    let states = config.options::<Nac<Casscf>>().states;
    let casscf = config.written::<Nac<Casscf>>() && !config.written::<Nevpt2Step>();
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
    if !config.options::<Nac<Casscf>>().mult_ediff && gap.abs() < SMALLEST_GAP {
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
