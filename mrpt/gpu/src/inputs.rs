//! Holds the arrays of one state the classes read, and the bars a reverse
//! walk adds onto, one for each of their fields.

use fb_core_gpu::device::{Part, PartMut};

#[cfg(doc)]
use crate::integrals::Counts;

/// Holds one state's arrays the classes read, each dense row-major on gpu0
/// but the orbital energies, which the host finish reads.
///
/// The state has `n_act` active, `n_core` correlated core and `n_virt`
/// virtual orbitals ([`Counts`]). The energy is a function of `(h, B, c)`
/// through them: B through the slabs, the CI vector through the RDMs. Sr,
/// Si and Sir read the `h1e_v_*`; Sr, Si, Sir, Srs and Sij dm3, and Sr and
/// Si f3ca and f3ac.
#[derive(Clone, Copy)]
pub struct EnergyInputs<'a> {
    /// The active `h1eff`, `n_act²`.
    pub h1e: Part<'a, f64>,
    /// `h2e[t, u, v, w] = (tv|uw)`, `n_act⁴`, as
    /// [`h2e`](crate::integrals::h2e) writes it.
    pub h2e: Part<'a, f64>,
    /// `h1eff[v, a] − Σ_b (vb|ba)`, `n_virt × n_act`: Sr's.
    pub h1e_v_sr: Part<'a, f64>,
    /// `h1eff[a, c]`, `n_act × n_core`: Si's.
    pub h1e_v_si: Part<'a, f64>,
    /// `h1eff[v, c]`, `n_virt × n_core`: Sir's.
    pub h1e_v_sir: Part<'a, f64>,
    /// The spin-summed 1-RDM, `n_act²`.
    pub dm1: Part<'a, f64>,
    /// The 2-RDM, `n_act⁴`, PySCF `make_dm123`'s.
    pub dm2: Part<'a, f64>,
    /// The 3-RDM, `n_act⁶`, `make_dm123`'s, not reordered.
    pub dm3: Part<'a, f64>,
    /// PySCF's f3ca, `n_act⁶`.
    pub f3ca: Part<'a, f64>,
    /// PySCF's f3ac, `n_act⁶`.
    pub f3ac: Part<'a, f64>,
    /// The identity, `n_act²`: the intermediates' δ.
    pub delta: Part<'a, f64>,
    /// The canonical correlated core orbital energies, `n_core`, host.
    pub e_core: &'a [f64],
    /// The canonical virtual orbital energies, `n_virt`, host.
    pub e_virt: &'a [f64],
}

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
