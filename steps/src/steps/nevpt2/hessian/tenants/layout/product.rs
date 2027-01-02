//! The product's part of [`layout`](super::layout): its sizes
//! ([`sizes`]), then its tenants, a QD state's, the work and M¹
//! ([`product`]), and the host ends ([`host_ends`]).

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::device::syevd_lwork;
use fb_mrpt::nevpt2::hessian::{
    degenerate_readings_scratch, degenerate_scratch, rotation_scratch, sc_product_terms_direction,
    sc_product_terms_scratch,
};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_scratch, product_len, qd_pc_hessian_product_scratch,
    qd_pc_uniform_hessian_product_scratch, qd_sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::hessian_tangents::{qd_tangents_scratch, tangents_scratch};

use super::{Counts, Laid};
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::hessian::batches::{batched, loop_scratch};
use crate::steps::nevpt2::hessian::product::{Pc, directions};
use crate::steps::nevpt2::hessian::qd;
use crate::steps::nevpt2::hessian::tenants::attribution::Composite;
use crate::steps::nevpt2::hessian::tenants::{BATCH, LAbTenants, Own, PcTenants, RUN};
use crate::steps::nevpt2::response::derivative_state;
use crate::{Contraction, HessianTable, Nevpt2Step};

/// A scratch's doubles on gpu0, its host end's and its host work's.
#[derive(Clone, Copy)]
struct Doubles {
    device: usize,
    host: usize,
    work: usize,
}

/// The product's sizes: the tangents' scratch and its host end, PC's
/// floor and work, the directions a chunk takes, the product's scratch
/// at them, PC's products' lengths and the degenerate pairs' readings,
/// device and host.
pub(super) struct Sizes {
    tangents: usize,
    tangents_host: usize,
    pub(super) pc: Option<Pc>,
    pub(super) directions: usize,
    product: Doubles,
    pc_len: [usize; 2],
    /// The pairing's host end, `k²`, a QD state's.
    h_hvp: usize,
    degenerate: (usize, usize),
    /// The loop's own doubles of the scratch where the product goes by
    /// batches.
    batched: Option<usize>,
}

impl Sizes {
    /// The directions of a batch, where the product goes by batches.
    pub(super) fn batch(&self) -> Option<usize> {
        self.batched.map(|_| self.directions)
    }
}

/// The product's scratch at `w` directions.
///
/// # Errors
/// The scratches' size queries'.
fn product_at(c: &Counts<'_>, sigma: &SigmaSpans, pc: Option<Pc>, w: usize) -> Result<Doubles> {
    let (f, r, x) = (c.f, c.r, c.x);
    let (device, host, work) = match pc {
        Some(pc) if pc.uniform => {
            qd_pc_uniform_hessian_product_scratch(f, sigma, r, w, (BATCH, pc.lwork))
        }
        Some(pc) if c.quasi => qd_pc_hessian_product_scratch(f, sigma, r, w, (BATCH, pc.lwork)),
        Some(pc) => pc_hessian_product_scratch(f, sigma, w, (BATCH, pc.lwork)),
        None if c.quasi => qd_sc_hessian_product_scratch(f, sigma, r, w, BATCH),
        None => {
            // `sc_product_terms_scratch` holds the more of k and four
            // directions' sets: charged at the chunk's width instead.
            let (all, host, work) = sc_product_terms_scratch(f, sigma, x, BATCH)?;
            let per = sc_product_terms_direction(f, sigma);
            Ok(((all + w * per).saturating_sub(x.max(4) * per), host, work))
        }
    }?;
    Ok(Doubles { device, host, work })
}

/// [`Sizes`] over `sigma`, `lwork` syevd's work at an order on gpu0.
///
/// # Errors
/// `lwork`'s; [`directions`]'; the scratches' size queries'.
pub(super) fn sizes(
    c: &Counts<'_>,
    sigma: &SigmaSpans,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Sizes> {
    let shared = c.shared;
    let (f, a, x, r, rd, quasi) = (c.f, c.a, c.x, c.r, c.rd, c.quasi);
    let s = RUN;
    let (tangents, tangents_host) = match quasi {
        true => qd_tangents_scratch(f, c.dim, r, 3 * s)?,
        false => tangents_scratch(f, c.dim, 3 * s)?,
    };
    let nevpt2 = shared.options::<Nevpt2Step>();
    // The uniform space's walks solve the roots' stacks, n times the order.
    let uniform = quasi && !nevpt2.perturbers.is_state_specific();
    let stacked = if uniform { r } else { 1 };
    let table = shared.options::<crate::steps::hessian::sum::Hessian<crate::Scf>>();
    let pc = match nevpt2.contraction {
        Contraction::Sc => None,
        Contraction::Pc => Some(Pc {
            floor: HessianTable::floor(&shared.config),
            lwork: syevd_lwork(1..=stacked * a.pow(3).max(2 * a * a), lwork)?,
            keyed: table.coordinates.is_some(),
            uniform,
            state: derivative_state(&shared.config),
        }),
    };
    let limit = shared.options::<EriStep>().mem_per_gpu;
    let directions = directions(f, sigma, x, rd, pc, quasi.then_some(r), limit)?;
    let product = product_at(c, sigma, pc, directions)?;
    let (pc_len, degenerate) = match pc {
        // Every direction's product and the pairing, a product along a
        // partner over the first; the uniform space has no degenerate
        // pair's readings.
        Some(pc) if pc.uniform => ([x * product_len(f, rd), x * x], (0, 0)),
        // A batch's products are its slab's, and the readings of a width of
        // pairs at a time, their Λ̇ there too.
        Some(_) if !quasi => (
            [0, x * (x + directions)],
            (
                degenerate_readings_scratch(f, rd, x, 0).0,
                degenerate_readings_scratch(f, rd, x, directions).1,
            ),
        ),
        Some(_) => (
            [x * product_len(f, rd), x * x],
            degenerate_scratch(f, rd, x),
        ),
        // Every direction's product and a partnered pair's two, and the
        // pairing.
        None if quasi => ([(x + 2) * product_len(f, rd), x * x], (0, 0)),
        None => ([0, 0], (0, 0)),
    };
    Ok(Sizes {
        tangents,
        tangents_host,
        pc,
        directions,
        product,
        h_hvp: if quasi { pc_len[1] } else { 0 },
        pc_len,
        degenerate,
        batched: batched(pc, quasi).then(|| loop_scratch(f, directions)),
    })
}

/// The product's tenants, one root's own or a QD state's, the work and
/// M¹, and the rotation terms' host end.
pub(super) struct Product {
    pub(super) pc_tenants: PcTenants,
    pub(super) own: Own,
    pub(super) work: Span<f64>,
    pub(super) m1: Span<f64>,
    pub(super) rotation_host: usize,
}

/// The product's tenants after the operator's, at `sizes`: a QD state's
/// own where there is no `l_ab`, one root's.
///
/// # Errors
/// A QD state's layout's.
pub(super) fn product(
    c: &Counts<'_>,
    sigma: &SigmaSpans,
    sizes: &Sizes,
    l_ab: Option<LAbTenants>,
    laid: &mut Laid,
) -> Result<Product> {
    let (f, q, x) = (c.f, c.q, c.x);
    let Sizes {
        tangents,
        pc,
        directions,
        product,
        pc_len,
        h_hvp,
        degenerate,
        batched,
        ..
    } = *sizes;
    let pc_tenants = PcTenants {
        products: pc_len.map(|l| laid.device.span(l)),
        info: laid.device.span(1),
        h_info: laid.pinned.span(1),
        h_hvp: laid.pinned.span(h_hvp),
        degenerate: laid.device.span(degenerate.0),
    };
    let (rotation, rotation_host) = rotation_scratch(f, x);
    let next = product_at(c, sigma, pc, directions + 1).map_or(product.device, |p| p.device);
    laid.measured.work = [tangents, product.device, rotation, next];
    let own = match l_ab {
        Some(l_ab) => Own::One(l_ab),
        None => Own::Qd(laid.of(Composite::Qd, |d, p| {
            let shape = qd::Shape {
                dims: &c.shared.dims.eri,
                sigma,
                sets: c.sets,
                orbitals: c.orbitals,
                dim: c.dim,
                count: c.count,
                k: x,
                partnered: pc.is_none(),
            };
            qd::layout(d, p, &shape, c.weights.clone())
        })?),
    };
    let work = [tangents, product.device, rotation, batched.unwrap_or(0)];
    let work = laid.device.span(work.into_iter().max().unwrap_or(0));
    let m1 = laid.device.span(3 * q * q);
    Ok(Product {
        pc_tenants,
        own,
        work,
        m1,
        rotation_host,
    })
}

/// The host ends: every first derivative, I^x Z and the reads.
pub(super) struct HostEnds {
    pub(super) h_first: [Span<f64>; 4],
    pub(super) h_lxl: Span<f64>,
    pub(super) h_work: Span<f64>,
    pub(super) h_end: Span<f64>,
    pub(super) h_slab: Span<f64>,
    pub(super) h_b: Span<f64>,
    pub(super) h_io: Span<f64>,
    pub(super) h_kappa: Span<f64>,
    pub(super) h_energy: Span<f64>,
}

/// The host ends after `pinned`'s other tenants, the rotation terms'
/// `rotation_host` among the three calls'.
pub(super) fn host_ends(
    c: &Counts<'_>,
    sizes: &Sizes,
    rotation_host: usize,
    pinned: &mut Layout,
) -> HostEnds {
    let (n, q, a, m, x) = (c.n, c.q, c.a, c.m, c.x);
    let (size, count, rd) = (c.size(), c.count, c.rd);
    let ao = x * n * n;
    let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let h_lxl = pinned.span(x * size);
    let h_work = pinned.span(sizes.product.work);
    let host_end = [
        sizes.tangents_host,
        sizes.product.host,
        rotation_host,
        sizes.degenerate.1,
    ];
    let h_end = pinned.span(host_end.into_iter().max().unwrap_or(0));
    let h_slab = pinned.span(q * a * m);
    let h_b = pinned.span(q * m * m);
    let io = [x * size, x * m * m, x * count, x * rd, x * x, rd];
    let h_io = pinned.span(io.into_iter().max().unwrap_or(0));
    let (h_kappa, h_energy) = (pinned.span(x * m * m), pinned.span(2));
    HostEnds {
        h_first,
        h_lxl,
        h_work,
        h_end,
        h_slab,
        h_b,
        h_io,
        h_kappa,
        h_energy,
    }
}
