//! `ccsd_response`'s scratch on gpu0, its [`Tenants`].

use fb_core_gpu::budget::{Layout, Span};
use fb_scf::Cphf;

use crate::steps::ccsd::cut::Cut;

/// The step's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and the body's carving: the CPHF's system at one column
/// ([`Cphf::new`]); then ℓ, z, x, P⁰ in the MO and P in the AO basis,
/// `G(D^x)`, X⁰, `C X⁰`, W, `C_occ diag ε`, `C_occᵀ G C_occ` and `C_occ`
/// times it on the device; pinned, the host ends of the five that go up and
/// the three that come down.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) cphf: Cphf,
    pub(super) l: Span<f64>,
    pub(super) z: Span<f64>,
    pub(super) x: Span<f64>,
    pub(super) p0: Span<f64>,
    pub(super) p_ao: Span<f64>,
    pub(super) g_x: Span<f64>,
    pub(super) x0: Span<f64>,
    pub(super) half: Span<f64>,
    pub(super) w_ao: Span<f64>,
    pub(super) c_eps: Span<f64>,
    pub(super) g_oo: Span<f64>,
    pub(super) c_g: Span<f64>,
    pub(super) h_l: Span<f64>,
    pub(super) h_x: Span<f64>,
    pub(super) h_p0: Span<f64>,
    pub(super) h_x0: Span<f64>,
    pub(super) h_c_eps: Span<f64>,
    pub(super) h_z: Span<f64>,
    pub(super) h_p_ao: Span<f64>,
    pub(super) h_w_ao: Span<f64>,
}

/// The layout at `cut`.
pub(super) fn tenants(cut: &Cut) -> Tenants {
    let (n, o) = (cut.f + cut.o + cut.v, cut.f + cut.o);
    let (vo, fo, n2) = (cut.v * o, cut.f * cut.o, n * n);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    Tenants {
        cphf: Cphf::new(&mut device, &mut pinned, fb_scf::Dims { n, o }, 1),
        l: device.span(vo),
        z: device.span(vo),
        x: device.span(fo),
        p0: device.span(n2),
        p_ao: device.span(n2),
        g_x: device.span(n2),
        x0: device.span(n2),
        half: device.span(n2),
        w_ao: device.span(n2),
        c_eps: device.span(n * o),
        g_oo: device.span(o * o),
        c_g: device.span(n * o),
        h_l: pinned.span(vo),
        h_x: pinned.span(fo),
        h_p0: pinned.span(n2),
        h_x0: pinned.span(n2),
        h_c_eps: pinned.span(n * o),
        h_z: pinned.span(vo),
        h_p_ao: pinned.span(n2),
        h_w_ao: pinned.span(n2),
        device,
        pinned,
    }
}
