//! The loop's buffers on gpu0 and what is made of them without a run.
//!
//! The [`Tenants`], their carve from the step's scratch at the loop's
//! layout ([`Loop::carve`]), and a load's rebuild of D in place of the
//! turns ([`Loop::load`]).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Lease};
use fb_core_gpu::device::GpuResources;
use fb_orbital_opt::gdm::GdmTenants;
use fb_recipes::diis::{DiisRing, EnergyRing};

use super::Loop;
use super::passes::read_loaded;
use crate::GPU0;
use crate::layout::ScfLayout;
use crate::open::{Occupations, Open, spin_densities};
use crate::roothaan::closed_density;

impl<'a> Loop<'a> {
    /// The loop on gpu0: its reads `[S, H, X]`, the C, ε and D it leaves
    /// (`products`), each `n_ao²` but ε's `n_ao`, an open shell's
    /// published Fock matrix, and its tenants of gpu0's `scratch`, carved
    /// at the layout `l`; an open shell's identity uploaded on `gpu`'s
    /// stream.
    ///
    /// # Errors
    /// The identity's upload's enqueue.
    pub fn carve(
        products: [&'a mut DeviceBuf<f64>; 3],
        fock: Option<&'a mut DeviceBuf<f64>>,
        reads: [&'a DeviceBuf<f64>; 3],
        gpu: &GpuResources,
        scratch: &'a Lease<'_>,
        l: ScfLayout,
    ) -> Result<Self> {
        let [c, epsilon, d] = products;
        let [s, h, x] = reads;
        let (n, options) = (l.dims.0, l.options);
        let (cdiis_below, ediis_above) = (options.cdiis_below, options.ediis_above);
        let dev = |span| scratch.device(GPU0, span);
        let (gdm, gdm_host) = match l.gdm {
            Some(spans) => {
                let (tenants, host) = spans.carve(scratch);
                (Some(tenants), Some(host))
            }
            None => (None, None),
        };
        let tenants = Tenants {
            s,
            h,
            x,
            c,
            epsilon,
            d,
            fock,
            j: dev(l.j),
            k: dev(l.k),
            f: dev(l.f),
            f_star: dev(l.f_star),
            f_ortho: dev(l.f_ortho),
            error: dev(l.error),
            t1: dev(l.t1),
            t2: dev(l.t2),
            scalars: dev(l.scalars),
            diis: DiisRing {
                iterates: dev(l.iterates),
                residuals: dev(l.residuals),
                gram: dev(l.gram),
                coefficients: dev(l.coefficients),
                singular: scratch.device(GPU0, l.singular),
                energy: l.energy.map(|e| EnergyRing {
                    densities: dev(e.densities),
                    spin_focks: e.spin_focks.map(dev),
                    energies: dev(e.energies),
                    traces: dev(e.traces),
                    coefficients: dev(e.coefficients),
                    model: dev(e.model),
                    cdiis_below,
                    ediis_above,
                }),
            },
            work: dev(l.work),
            info: scratch.device(GPU0, l.info),
            open: match l.open {
                Some(spans) => Some(Open::carve(gpu, scratch, spans, n)?),
                None => None,
            },
            gdm,
        };
        Ok(Loop {
            tenants,
            host: l.host,
            gdm_host,
            follow: l.follow,
            trah: l.trah,
            dims: l.dims,
            options,
        })
    }

    /// A load, in place of the loop (`docs/step_files.md`, "Loading"): C
    /// and ε, read by the caller, staged into their pinned tenants and
    /// uploaded to gpu0; D rebuilt there from C by the loop's routine; then
    /// D read on the host, after the step's last enqueue, every copy
    /// joined, one wait, into `d_host`. An open shell's Fock matrix is the
    /// caller's to upload.
    ///
    /// # Errors
    /// An enqueue's or the read's failure.
    pub fn load(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        [c, epsilon]: [&[f64]; 2],
        d_host: &mut [f64],
    ) -> Status {
        let Loop {
            tenants: mut lp,
            host,
            dims: (n, n_alpha, n_beta),
            ..
        } = self;
        let mut h_c = scratch.pinned(GPU0, host.h_c);
        let mut h_epsilon = scratch.pinned(GPU0, host.h_epsilon);
        h_c.copy_from_slice(c);
        h_epsilon.copy_from_slice(epsilon);
        // C's copy is dropped: its host end is a tenant of the lease, and D's
        // product after it is on the same stream.
        drop(gpu.stream().upload(&mut *lp.c, h_c)?);
        match lp.open.as_mut() {
            Some(o) => {
                let occ = Occupations {
                    n,
                    alpha: n_alpha,
                    beta: n_beta,
                };
                spin_densities(gpu, occ, &*lp.c, o, &mut *lp.d)
            }
            None => closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d),
        }?;
        let on = gpu.stream();
        let read = on
            .upload(&mut *lp.epsilon, h_epsilon)?
            .join(on.download(scratch.pinned(GPU0, host.h_d), &*lp.d)?)?;
        d_host.copy_from_slice(&read_loaded(read)?.1);
        Ok(())
    }
}

/// The loop's buffers on gpu0: the matrices it reads, C, ε and D it
/// leaves, and its tenants of the step's scratch.
pub(crate) struct Tenants<'a> {
    pub(crate) s: &'a DeviceBuf<f64>,
    pub(crate) h: &'a DeviceBuf<f64>,
    pub(crate) x: &'a DeviceBuf<f64>,
    pub(crate) c: &'a mut DeviceBuf<f64>,
    pub(crate) epsilon: &'a mut DeviceBuf<f64>,
    pub(crate) d: &'a mut DeviceBuf<f64>,
    /// An open shell's published Fock matrix.
    pub(crate) fock: Option<&'a mut DeviceBuf<f64>>,
    pub(crate) j: DeviceScratch<'a, f64>,
    pub(crate) k: DeviceScratch<'a, f64>,
    pub(crate) f: DeviceScratch<'a, f64>,
    pub(crate) f_star: DeviceScratch<'a, f64>,
    pub(crate) f_ortho: DeviceScratch<'a, f64>,
    pub(crate) error: DeviceScratch<'a, f64>,
    pub(crate) t1: DeviceScratch<'a, f64>,
    pub(crate) t2: DeviceScratch<'a, f64>,
    pub(crate) scalars: DeviceScratch<'a, f64>,
    pub(crate) diis: DiisRing<'a>,
    pub(crate) work: DeviceScratch<'a, f64>,
    pub(crate) info: DeviceScratch<'a, i32>,
    pub(crate) open: Option<Open<'a>>,
    /// With GDM, its tenants.
    pub(crate) gdm: Option<GdmTenants<'a>>,
}
