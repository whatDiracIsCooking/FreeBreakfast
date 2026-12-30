//! Holds the bars a reverse walk adds onto, one for each field of a
//! state's energy inputs.

use fb_core_gpu::device::PartMut;

#[cfg(doc)]
use super::sc::EnergyInputs;

/// Holds the bars on one state's [`EnergyInputs`], each the field's layout
/// and length, every one **added onto**.
///
/// The caller zeroes them, and a class's reverse adds its energy's raw
/// partial derivatives at fixed everything else. δ, an identity, takes
/// none.
pub struct EnergyBars<'a> {
    /// On the active `h1eff`, `n_act²`.
    pub h1e: PartMut<'a, f64>,
    /// On `h2e`, `n_act⁴`.
    pub h2e: PartMut<'a, f64>,
    /// On `h1e_v_sr`, `n_virt × n_act`.
    pub h1e_v_sr: PartMut<'a, f64>,
    /// On `h1e_v_si`, `n_act × n_core`.
    pub h1e_v_si: PartMut<'a, f64>,
    /// On `h1e_v_sir`, `n_virt × n_core`.
    pub h1e_v_sir: PartMut<'a, f64>,
    /// On dm1, `n_act²`.
    pub dm1: PartMut<'a, f64>,
    /// On dm2, `n_act⁴`.
    pub dm2: PartMut<'a, f64>,
    /// On dm3, `n_act⁶`.
    pub dm3: PartMut<'a, f64>,
    /// On f3ca, `n_act⁶`.
    pub f3ca: PartMut<'a, f64>,
    /// On f3ac, `n_act⁶`.
    pub f3ac: PartMut<'a, f64>,
    /// On the correlated core orbital energies, `n_core`, host.
    pub e_core: &'a mut [f64],
    /// On the virtual orbital energies, `n_virt`, host.
    pub e_virt: &'a mut [f64],
}
