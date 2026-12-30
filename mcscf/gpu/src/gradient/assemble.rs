//! Assembles one functional in the tenants: its RDMs, D and W, `F + F_L`,
//! the widened store, the Coulomb pairs and the pass.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{
    Bases, CoulombPair, EriDims, EriManager, FitOf, GradientInto, RunDensity, Store,
    ThreeCenterInto,
};

use super::root_pairs::Combination;
#[cfg(doc)]
use super::spans::fock_len;
use super::state_specific::{add_coulomb_weight, whole};
use super::tenants::omega_of;
use super::widened::Rdms;
use super::{GPU0, LAGRANGIAN_PAIRS, MoAdjoint, Tenants};
use crate::as_i32;
use crate::orbital_pairs::Pairs;

mod fock;
mod stages;

use stages::lambda_host_rows;

/// The manager's side of a pass: the manager, its dimensions, and the
/// orbital and aux sets it was built for.
#[derive(Clone, Copy)]
pub(super) struct Eri<'p> {
    pub(super) manager: &'p EriManager,
    pub(super) dims: &'p EriDims,
    pub(super) basis: &'p BasisSet,
    pub(super) aux: &'p BasisSet,
}

/// What one functional is assembled from, each as [`Tenants::lagrangian`]
/// takes it: the orbitals, the solution, the functional, its multipliers,
/// F^I and the active-space integrals, and the extra MO adjoint when there
/// is one.
#[derive(Clone, Copy)]
pub(super) struct Inputs<'i, 's> {
    pub(super) c: Part<'i, f64>,
    pub(super) n_mo: usize,
    pub(super) n_core: usize,
    pub(super) n_act: usize,
    pub(super) alpha: &'i DeviceStringSet<'s>,
    pub(super) beta: &'i DeviceStringSet<'s>,
    pub(super) roots: Part<'i, f64>,
    pub(super) weights: &'i [f64],
    pub(super) mix: &'i [f64],
    pub(super) combination: Combination<'i>,
    pub(super) z_o: Part<'i, f64>,
    pub(super) z_c: Part<'i, f64>,
    pub(super) theta: &'i [f64],
    pub(super) inactive: Part<'i, f64>,
    pub(super) ppaa: Part<'i, f64>,
    pub(super) papa: Part<'i, f64>,
    pub(super) extra: Option<&'i MoAdjoint<'i>>,
}

/// Where a functional's pieces go: the host's store and its partner, D
/// and W on gpu0, and the pass's term and W_PQ.
pub(super) struct Outputs<'o, D, W> {
    pub(super) store: &'o mut [f64],
    pub(super) partner: &'o mut [f64],
    pub(super) d: &'o mut D,
    pub(super) w: &'o mut W,
    pub(super) gradient: GradientInto<'o>,
}

/// Where one adjoint's assembly goes: its store and the partner, each
/// [`Tenants::with_adjoints`]' two parts, and its D and W on gpu0.
pub(super) struct Slot<'o, 'b, D, W> {
    pub(super) store_device: Option<PartMut<'o, f64>>,
    pub(super) store: &'o mut [f64],
    pub(super) partner_device: Option<&'o mut PartMut<'b, f64>>,
    pub(super) partner: &'o mut [f64],
    /// Whether T is made here, else as an earlier call left it.
    pub(super) transform: bool,
    pub(super) d: &'o mut D,
    pub(super) w: &'o mut W,
    /// The adjoint, whose densities and fitted vectors the tenants hold
    /// at its place.
    pub(super) j: usize,
}

/// The densities [`pairs_of`] pairs the fitted vectors with: D_c and
/// `D_a^SA` shared, `D_a^L + D_aL` and D_cL an adjoint's each.
pub(super) struct PairTenants<'b, 't> {
    pub(super) d_core: &'b DeviceScratch<'t, f64>,
    pub(super) d_act: &'b DeviceScratch<'t, f64>,
    pub(super) d_response: &'b DeviceScratch<'t, f64>,
    pub(super) d_average: &'b DeviceScratch<'t, f64>,
}

/// One assembly's sizes, `dim` a root's length, its ω, and the extents
/// the BLAS takes, each within an `i32`.
#[derive(Clone, Copy)]
struct Sizes {
    n: usize,
    m: usize,
    a: usize,
    q: usize,
    nc: usize,
    o: usize,
    dim: usize,
    n_roots: usize,
    omega: f64,
    ni: i32,
    mi: i32,
    ai: i32,
    ci: i32,
    oi: i32,
    li: i32,
    ri: i32,
}

impl Sizes {
    /// The sizes of an assembly of `inputs` over `dims`, or the refusal
    /// of an extent past an `i32`.
    fn new(dims: &EriDims, inputs: &Inputs<'_, '_>, dim: usize, omega: f64) -> Result<Self> {
        let (n, m, a, q) = (dims.n_ao, inputs.n_mo, inputs.n_act, dims.n_aux);
        let (nc, o) = (inputs.n_core, inputs.n_core + inputs.n_act);
        let n_roots = inputs.weights.len();
        let (ni, mi, ai, ci, oi) = (as_i32(n)?, as_i32(m)?, as_i32(a)?, as_i32(nc)?, as_i32(o)?);
        let (li, ri) = (as_i32(dim)?, as_i32(n_roots)?);
        Ok(Self {
            n,
            m,
            a,
            q,
            nc,
            o,
            dim,
            n_roots,
            omega,
            ni,
            mi,
            ai,
            ci,
            oi,
            li,
            ri,
        })
    }
}

/// The device tenants of one assembly, each whole, as a slice the BLAS
/// and the copies take; `d_act` and `d_response` are the adjoint's own.
struct Device<'s> {
    d_core: PartMut<'s, f64>,
    d_act: PartMut<'s, f64>,
    half: PartMut<'s, f64>,
    sym: PartMut<'s, f64>,
    gamma: PartMut<'s, f64>,
    gamma2: PartMut<'s, f64>,
    d_response: PartMut<'s, f64>,
    d_average: PartMut<'s, f64>,
    l_core: PartMut<'s, f64>,
    l_act: PartMut<'s, f64>,
    jk_core: PartMut<'s, f64>,
    jk_act: PartMut<'s, f64>,
    fock: PartMut<'s, f64>,
    fock_in: PartMut<'s, f64>,
    fock_work: PartMut<'s, f64>,
    rdm: PartMut<'s, f64>,
    z: PartMut<'s, f64>,
    plus_minus: PartMut<'s, f64>,
    theta: PartMut<'s, f64>,
    wide: PartMut<'s, f64>,
    chunk: PartMut<'s, f64>,
}

/// The host work of one assembly, by name: the adjoint's six fitted
/// vectors, γ̄, Γ̄, γ_L and Γ_L, the two left factors, κ, the store's
/// scratch and a one-hot mix.
struct Work<'s> {
    vectors: &'s mut [f64],
    gbar: &'s mut [f64],
    g2bar: &'s mut [f64],
    gl: &'s mut [f64],
    g2l: &'s mut [f64],
    lc: &'s mut [f64],
    la: &'s mut [f64],
    kappa: &'s mut [f64],
    tmp: &'s mut [f64],
    one_hot: &'s mut [f64],
}

impl<'s> Work<'s> {
    /// The tenants' host work split at the sizes `x`, adjoint `j`'s
    /// fitted vectors among the `k` adjoints' at its head.
    fn split(h_work: &'s mut [f64], x: &Sizes, k: usize, j: usize) -> Self {
        let Sizes {
            m,
            a,
            q,
            o,
            n_roots,
            ..
        } = *x;
        let (vectors, rest) = h_work.split_at_mut(6 * q * k);
        let vectors = &mut vectors[6 * q * j..6 * q * (j + 1)];
        let (gbar, rest) = rest.split_at_mut(a * a);
        let (g2bar, rest) = rest.split_at_mut(a.pow(4));
        let (gl, rest) = rest.split_at_mut(a * a);
        let (g2l, rest) = rest.split_at_mut(a.pow(4));
        let (lc, rest) = rest.split_at_mut(m * o);
        let (la, rest) = rest.split_at_mut(m * o);
        let (kappa, rest) = rest.split_at_mut(m * m);
        let (tmp, one_hot) = rest.split_at_mut(q * o * o);
        let one_hot = &mut one_hot[..n_roots];
        Self {
            vectors,
            gbar,
            g2bar,
            gl,
            g2l,
            lc,
            la,
            kappa,
            tmp,
            one_hot,
        }
    }
}

/// The tenants split for one assembly: the device's, the host work, and
/// the two host ends, each taken and put back.
struct Split<'s, 'a> {
    device: Device<'s>,
    h_work: &'s mut [f64],
    h_io: &'s mut Option<PinnedScratch<'a, f64>>,
    h_chunk: &'s mut Option<PinnedScratch<'a, f64>>,
}

/// One assembly in the tenants: what its stages read, and the tenants
/// they write.
struct Assembly<'s, 'i, 't> {
    x: Sizes,
    inputs: Inputs<'i, 't>,
    pairs: Pairs,
    device: Device<'s>,
    work: Work<'s>,
}

impl<'a> Tenants<'a> {
    /// The body of [`Self::lagrangian`], [`Self::coupling`],
    /// [`Self::combination`] and [`Self::with_adjoint`]: the functional at
    /// the mix's RDMs, plus the pairs' symmetrized transition RDMs when there
    /// are any, plus the extra
    /// adjoint's terms when there is one.
    #[track_caller]
    pub(super) fn functional<D, W>(
        &mut self,
        eri: Eri<'_>,
        held: &mut Held<'_>,
        inputs: &Inputs<'_, '_>,
        into: Outputs<'_, D, W>,
    ) -> Status
    where
        D: DeviceSliceMut<f64>,
        W: DeviceSliceMut<f64>,
    {
        EriManager::derivatives_reach(eri.dims)?;
        let Outputs {
            store,
            partner,
            d,
            w,
            gradient,
        } = into;
        self.assemble(
            eri,
            held,
            inputs,
            Slot {
                store_device: None,
                store: &mut *store,
                partner_device: None,
                partner: &mut *partner,
                transform: true,
                d,
                w,
                j: 0,
            },
        )?;
        let (n, q) = (eri.dims.n_ao, eri.dims.n_aux);
        let c = inputs.c;
        let left = match inputs.extra {
            Some(_) => c,
            None => part(&c, 0, n * (inputs.n_core + inputs.n_act)),
        };
        let Tenants {
            d_core,
            d_act,
            d_response,
            d_average,
            h_work,
            fit,
            pass,
            ..
        } = self;
        // `EriManager::gradient_stores` over the tenants' resident scratch,
        // which a body calls once: the fit in place with Wᴷ, then Wᴶ =
        // −¼ Σ_i (v_i e_iᵀ + e_i v_iᵀ) onto it, then pass two.
        let tenants = PairTenants {
            d_core: &*d_core,
            d_act: &*d_act,
            d_response: &*d_response,
            d_average: &*d_average,
        };
        let pairs = pairs_of(n * n, q, &tenants, 0, h_work);
        let GradientInto {
            three_center,
            w: w_pq,
            ..
        } = gradient;
        eri.manager.fit(
            eri.dims,
            held,
            fit,
            usize::MAX,
            FitOf::host(store, partner),
            w_pq,
        )?;
        add_coulomb_weight(w_pq, q, &pairs.map(|((d, _), e)| (d, e)));
        let coulomb = pairs.map(|(pair, _)| pair);
        eri.manager.three_center(
            eri.dims,
            Bases::new(eri.basis, eri.aux),
            held,
            pass,
            RunDensity {
                coulomb: &coulomb,
                store: Store::new(store, left, c, -1.0),
            },
            ThreeCenterInto {
                three_center,
                exchange: None,
            },
        )
    }

    /// The functional's D and W into the slot's `d` and `w`, its store
    /// into the slot's against T in its partner (made here where
    /// `transform`, else as an earlier call left it) and adjoint `j`'s
    /// densities and six fitted vectors in the tenants' (`pairs_of`'s):
    /// every piece of a pass but the fit and pass two. The store and its
    /// partner are [`Self::with_adjoints`]' two parts, the same leading
    /// rows of each on gpu0.
    #[track_caller]
    pub(super) fn assemble<D, W>(
        &mut self,
        eri: Eri<'_>,
        held: &mut Held<'_>,
        inputs: &Inputs<'_, '_>,
        mut slot: Slot<'_, '_, D, W>,
    ) -> Status
    where
        D: DeviceSliceMut<f64>,
        W: DeviceSliceMut<f64>,
    {
        let omega = omega_of(inputs.mix, inputs.weights.len())?;
        let pairs = Pairs::new(inputs.n_mo, inputs.n_core, inputs.n_act)?;
        let (dim, k) = (self.roots.2, self.k);
        let Split {
            device,
            h_work,
            h_io,
            h_chunk,
        } = self.split(slot.j, eri.dims.n_ao * eri.dims.n_ao);
        let mut io = h_io.take().expect("the host end is home");
        let x = Sizes::new(eri.dims, inputs, dim, omega)?;
        let mut call = Assembly {
            x,
            inputs: *inputs,
            pairs,
            device,
            work: Work::split(h_work, &x, k, slot.j),
        };

        let gpu = &*held.gpu(GPU0);
        // γ̄ and Γ̄ at the weights; γ_v and Γ_v from each root's one-hot RDMs.
        let rdms = scope!(debug, "rdms");
        io = call.rdms(gpu, io)?;
        io = call.multiplier_rdms(gpu, io)?;
        drop(rdms);
        io = call.response_factors(gpu, io)?;
        call.response_jk(eri, held)?;
        let gpu = &*held.gpu(GPU0);
        io = call.fock(gpu, io)?;
        call.weighted(gpu, &mut *slot.w)?;
        io = call.densities(gpu, io, &mut *slot.d)?;
        io = call.extra_terms(gpu, io, &mut *slot.d, &mut *slot.w)?;

        // T^w, the store's partner: C on the transform's left, so its slab
        // holds (Q, x, p) at Q + n_aux (x + rows p), x occupied, or with the
        // extra adjoint any orbital.
        let c = inputs.c;
        let (left, rows) = match inputs.extra {
            Some(_) => (c, x.m),
            None => (part(&c, 0, x.n * x.o), x.o),
        };
        if slot.transform {
            let slab_dev = (slot.partner_device.as_mut()).map(|p| {
                let len = p.len();
                part_mut(&mut **p, 0, len)
            });
            let slab = (slab_dev, &mut *slot.partner);
            (eri.manager).transform(eri.dims, eri.basis, held, (c, x.m), (left, rows), slab)?;
        }
        let gpu = &*held.gpu(GPU0);
        let assembly = scope!(debug, "store assembly");
        let ends = h_chunk.take().expect("the host end is home");
        let (io, ends) = call.store(gpu, &mut slot, rows, io, ends)?;
        let on = slot.store_device.as_ref().map_or(0, DeviceSlice::len);
        let ends = lambda_host_rows(gpu, inputs.extra, on, slot.store, ends)?;
        *h_chunk = Some(ends);
        drop(assembly);

        let vectors_scope = scope!(debug, "coulomb vectors");
        call.coulomb_vectors(eri, held)?;
        drop(vectors_scope);
        *h_io = Some(io);
        Ok(())
    }

    /// The tenants as one assembly takes them: each device tenant whole,
    /// `d_act` and `d_response` adjoint `j`'s `n2`, beside the host work
    /// and the two host ends.
    fn split(&mut self, j: usize, n2: usize) -> Split<'_, 'a> {
        let Tenants {
            d_core,
            d_act,
            half,
            sym,
            gamma,
            gamma2,
            d_response,
            d_average,
            l_core,
            l_act,
            jk_core,
            jk_act,
            fock,
            fock_in,
            fock_work,
            rdm,
            z,
            plus_minus,
            theta,
            wide,
            chunk,
            h_io,
            h_chunk,
            h_work,
            ..
        } = self;
        let device = Device {
            d_core: whole(d_core),
            d_act: part_mut(d_act, j * n2, n2),
            half: whole(half),
            sym: whole(sym),
            gamma: whole(gamma),
            gamma2: whole(gamma2),
            d_response: part_mut(d_response, j * n2, n2),
            d_average: whole(d_average),
            l_core: whole(l_core),
            l_act: whole(l_act),
            jk_core: whole(jk_core),
            jk_act: whole(jk_act),
            fock: whole(fock),
            fock_in: whole(fock_in),
            fock_work: whole(fock_work),
            rdm: whole(rdm),
            z: whole(z),
            plus_minus: whole(plus_minus),
            theta: whole(theta),
            wide: whole(wide),
            chunk: whole(chunk),
        };
        Split {
            device,
            h_work,
            h_io,
            h_chunk,
        }
    }
}

/// Adjoint `j`'s four Coulomb pairs (the module's "the pairs"), each beside
/// its own fitted vector, over the tenants' densities, D_c and `D_a^SA`
/// shared and adjoint `j`'s `D_a^L + D_aL` and D_cL of `n2` each, and its
/// six fitted vectors at the head of `work`, `q` each: d_{D_c}, d_L,
/// d_{D_cL}, d_{D_a^SA}, then `ω d_{D_c} + d_L + d_{D_cL}` and `d_{D_c} +
/// d_{D_a^SA}`.
pub(super) fn pairs_of<'b>(
    n2: usize,
    q: usize,
    tenants: &PairTenants<'b, '_>,
    j: usize,
    work: &'b [f64],
) -> [(CoulombPair<'b>, &'b [f64]); LAGRANGIAN_PAIRS] {
    let v = &work[6 * q * j..6 * q * (j + 1)];
    let (d_c, d_l, d_cl) = (&v[..q], &v[q..2 * q], &v[2 * q..3 * q]);
    let (d_sa, v1, v3) = (&v[3 * q..4 * q], &v[4 * q..5 * q], &v[5 * q..]);
    let at = j * n2;
    [
        ((v1, part(tenants.d_core, 0, n2)), d_c),
        ((d_c, part(tenants.d_act, at, n2)), d_l),
        ((v3, part(tenants.d_response, at, n2)), d_cl),
        ((d_cl, part(tenants.d_average, 0, n2)), d_sa),
    ]
}

/// `F + F_L`'s upload ([`fock_len`]'s layout) into `io` at `m = n_mo`,
/// `nc = n_core` and `a = n_act`, from κ and the average's and the
/// functional's RDMs, `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`.
pub(super) fn stage_fock(
    io: &mut [f64],
    m: usize,
    nc: usize,
    a: usize,
    kappa: &[f64],
    average: Rdms<'_>,
    functional: Rdms<'_>,
) {
    let (gbar, g2bar) = (average.gamma, average.gamma2);
    let (gl, g2l) = (functional.gamma, functional.gamma2);
    let (into, rest) = io.split_at_mut(m * m);
    into.copy_from_slice(kappa);
    let (k_ext, rest) = rest.split_at_mut(2 * m * a);
    let (gamma1, rest) = rest.split_at_mut(2 * a.pow(4));
    let (gamma23, rest) = rest.split_at_mut(a.pow(4));
    k_ext.fill(0.0);
    for u in 0..a {
        k_ext[m * u..m * (u + 1)].copy_from_slice(&kappa[m * (nc + u)..m * (nc + u + 1)]);
        k_ext[nc + u + m * (a + u)] = 1.0;
    }
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    for t in 0..a {
        for w in 0..a {
            for v in 0..a {
                for u in 0..a {
                    // Γ_tuvw at row u of column v + a (w + a t), Γ̄ over Γ_L.
                    let column = v + a * (w + a * t);
                    gamma1[u + 2 * a * column] = g2bar[at(t, u, v, w)];
                    gamma1[a + u + 2 * a * column] = g2l[at(t, u, v, w)];
                    // Γ̄_tαyβ + Γ̄_tαβy at row y = v of column α + a (β + a t),
                    // α = u and β = w.
                    gamma23[v + a * (u + a * (w + a * t))] =
                        g2bar[at(t, u, v, w)] + g2bar[at(t, u, w, v)];
                }
            }
        }
    }
    rest[..a * a].copy_from_slice(gbar);
    rest[a * a..2 * a * a].copy_from_slice(gl);
}
