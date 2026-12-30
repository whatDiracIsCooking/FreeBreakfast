//! Holds steps 4 and 5 of [`Tenants::rotated`]'s walk: the exchange
//! sides' slabs and the two passes.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, Part, part};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, CrossSide, HessianInto, ResidentScratch, Store};

use super::super::gauge::fitted;
use super::super::{Orbitals, Passes, Pieces, Rotation, SIDES, Shape, Stores, Tenants};
use super::{Cross, Slabs, Vectors, rotation_of};
use crate::gradient::whole;
use crate::{as_i32, home};

/// What the two passes read: gpu0's densities and factors, each whole, and
/// the fitted vectors.
struct PassReads<'t> {
    d: Part<'t, f64>,
    d_side: Part<'t, f64>,
    d_core: Part<'t, f64>,
    d_core_l: Part<'t, f64>,
    d_act: Part<'t, f64>,
    d_act_l: Part<'t, f64>,
    d_base: Part<'t, f64>,
    right: Part<'t, f64>,
    right_base: Part<'t, f64>,
    plus: Part<'t, f64>,
    minus: Part<'t, f64>,
    vectors: Vectors<'t>,
}

/// The explicit pass's resident scratch, the second pass's host end and
/// what both passes read, apart.
struct PassTenants<'t, 'a> {
    pass: &'t mut ResidentScratch<'a>,
    h_minus: &'t mut [f64],
    reads: PassReads<'t>,
}

/// One pass's pairs of cross sides and how many of them count: P₊'s, or at a
/// negative `sign` P₋'s, and with `with_base` the base's pair beside the
/// first; none without a core.
fn cross_sides<'s>(
    reads: &'s PassReads<'s>,
    orbitals: &Orbitals<'s>,
    slabs: &'s Slabs<'_>,
    shape: Shape,
    sign: f64,
    with_base: bool,
) -> Option<([[CrossSide<'s>; SIDES]; 2], usize)> {
    let n = shape.n;
    let (nc, o) = (orbitals.nc, orbitals.nc + orbitals.a);
    let sides = shape.q * nc * o;
    let (c_core, c_occ) = (orbitals.core, orbitals.occ);
    let Vectors {
        d_c,
        d_cl,
        v_side,
        v_side_l,
        v_side_b,
        ..
    } = reads.vectors;
    (nc > 0).then(|| {
        let factors = if sign > 0.0 {
            &reads.plus
        } else {
            &reads.minus
        };
        let (vector, density) = if sign > 0.0 {
            (v_side_l, reads.d_side)
        } else {
            (v_side, reads.d)
        };
        let (t_vector, t_density) = if sign > 0.0 {
            (d_c, reads.d_core)
        } else {
            (d_cl, reads.d_core_l)
        };
        let first = CrossSide::new(
            &slabs.side[..sides],
            part(factors, 0, n * nc),
            part(factors, 0, n * o),
            (vector, density),
        );
        let second = CrossSide::new(
            &slabs.partner_side[..sides],
            c_core,
            reads.right,
            (t_vector, t_density),
        );
        let base_pair = (sign > 0.0 && with_base).then(|| {
            [
                CrossSide::new(
                    &slabs.base_side[..sides],
                    c_core,
                    c_occ,
                    (v_side_b, reads.d_base),
                ),
                CrossSide::new(
                    &slabs.base_partner_side[..sides],
                    c_core,
                    reads.right_base,
                    (d_c, reads.d_core),
                ),
            ]
        });
        match base_pair {
            Some(base_pair) => ([[first, second], base_pair], 2),
            None => ([[first, second]; 2], 1),
        }
    })
}

impl<'a> Tenants<'a> {
    /// Step 4, the rotation's: the exchange sides' slabs, `(Q, i, p)` at
    /// `Q + n_aux (i + n_core p)`, fitted by L⁻ᵀ, the host ends taken and
    /// handed back: c′ of (C_core, C_occ)'s pairs, `T′_ip = Σ_r K_ri T_pr +
    /// K_rp T_ir`, and c G, `(T G)_ip`, from T^w's `T_xr` at `Q + n_aux (x
    /// + n_occ r)`.
    #[track_caller]
    pub(super) fn rotated_sides(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        qi: i32,
        gamma: &[f64],
        k: &[f64],
        partner: &[f64],
    ) -> Result<[PinnedScratch<'a, f64>; SIDES]> {
        let Shape { m, q, .. } = self.shape;
        let (nc, a) = (orbitals.nc, orbitals.a);
        let o = nc + a;
        let Tenants {
            factor,
            core,
            h_side,
            h_partner_side,
            ..
        } = self;
        let (factor, mut core) = (whole(factor), whole(core));
        let (mut side, mut partner_side) = (home(h_side, "side"), home(h_partner_side, "side"));
        if nc > 0 {
            let t = |x: usize, r: usize| q * (x + o * r);
            side[..q * nc * o].fill(0.0);
            partner_side[..q * nc * o].fill(0.0);
            for p in 0..o {
                for i in 0..nc {
                    let to = q * (i + nc * p);
                    for r in 0..m {
                        let (ki, kp) = (k[r + m * i], k[r + m * p]);
                        let (from_p, from_i) = (t(p, r), t(i, r));
                        for j in 0..q {
                            side[to + j] += ki * partner[from_p + j] + kp * partner[from_i + j];
                        }
                    }
                    if p < nc {
                        partner_side[to..to + q].copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    } else {
                        for u in 0..a {
                            let g = gamma[u + a * (p - nc)];
                            let from = t(i, nc + u);
                            for j in 0..q {
                                partner_side[to + j] += g * partner[from + j];
                            }
                        }
                    }
                }
            }
            side = fitted(gpu, &factor, &mut core, side, qi, as_i32(nc * o)?)?;
            side = turn_read!(gpu.stream().download(side, &core)?)?;
            partner_side = fitted(gpu, &factor, &mut core, partner_side, qi, as_i32(nc * o)?)?;
            partner_side = turn_read!(gpu.stream().download(partner_side, &core)?)?;
        }
        Ok([side, partner_side])
    }

    /// Step 4, the base's: c, `T_ip` over (C_core, C_occ), and c G_b, as
    /// [`Tenants::build`]'s at ω = 1, from T^w's occupied block, the host
    /// ends taken and handed back.
    #[track_caller]
    pub(super) fn base_sides(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        qi: i32,
        base: Option<(&[f64], &[f64])>,
        partner: &[f64],
    ) -> Result<[PinnedScratch<'a, f64>; SIDES]> {
        let q = self.shape.q;
        let (nc, a) = (orbitals.nc, orbitals.a);
        let o = nc + a;
        let Tenants {
            factor,
            core,
            rotation,
            ..
        } = self;
        let Rotation {
            h_base_side,
            h_base_partner_side,
            ..
        } = rotation_of(rotation);
        let (factor, mut core) = (whole(factor), whole(core));
        let (mut base_side, mut base_partner_side) = (
            home(h_base_side, "base side"),
            home(h_base_partner_side, "base side"),
        );
        if let (Some((gamma_b, _)), true) = (base, nc > 0) {
            let t = |x: usize, r: usize| q * (x + o * r);
            base_partner_side[..q * nc * o].fill(0.0);
            for p in 0..o {
                for i in 0..nc {
                    let to = q * (i + nc * p);
                    base_side[to..to + q].copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    if p < nc {
                        base_partner_side[to..to + q]
                            .copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    } else {
                        for u in 0..a {
                            let g = gamma_b[u + a * (p - nc)];
                            let from = t(i, nc + u);
                            for j in 0..q {
                                base_partner_side[to + j] += g * partner[from + j];
                            }
                        }
                    }
                }
            }
            base_side = fitted(gpu, &factor, &mut core, base_side, qi, as_i32(nc * o)?)?;
            base_side = turn_read!(gpu.stream().download(base_side, &core)?)?;
            base_partner_side = fitted(
                gpu,
                &factor,
                &mut core,
                base_partner_side,
                qi,
                as_i32(nc * o)?,
            )?;
            base_partner_side = turn_read!(gpu.stream().download(base_partner_side, &core)?)?;
        }
        Ok([base_side, base_partner_side])
    }

    /// The explicit pass's resident scratch, the second pass's host end
    /// and what both passes read, apart, at `o` occupied orbitals.
    fn pass_tenants(&mut self, o: usize) -> PassTenants<'_, 'a> {
        let Shape { n, q, .. } = self.shape;
        let Tenants {
            d,
            d_core,
            d_act,
            right,
            pass,
            rotation,
            ..
        } = self;
        let Rotation {
            plus,
            minus,
            d_core: d_core_l,
            d_act: d_act_l,
            d_side,
            d_base,
            right_base,
            h_vectors,
            h_minus,
            ..
        } = rotation_of(rotation);
        PassTenants {
            pass,
            h_minus: &mut h_minus[..],
            reads: PassReads {
                d: part(d, 0, n * n),
                d_side: part(d_side, 0, n * n),
                d_core: part(d_core, 0, n * n),
                d_core_l: part(d_core_l, 0, n * n),
                d_act: part(d_act, 0, n * n),
                d_act_l: part(d_act_l, 0, n * n),
                d_base: part(d_base, 0, n * n),
                right: part(right, 0, n * o),
                right_base: part(right_base, 0, n * o),
                plus: part(plus, 0, n * o),
                minus: part(minus, 0, n * o),
                vectors: Vectors::of(h_vectors, q),
            },
        }
    }

    /// Step 5, the two passes: the widened store's columns `[0, cut)` with
    /// the first two pairs and P₊'s cross, the base's pair of sides beside
    /// it, `[cut, n_mo)` with the other two and P₋'s, the slab of P₋'s side
    /// −c′; the second's pieces into the rotation's own host end.
    pub(super) fn two_passes(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        cross: &Cross<'_>,
        stores: &Stores<'_>,
        slabs: &mut Slabs<'_>,
        into: &mut Pieces<'_>,
    ) -> Status {
        let shape = self.shape;
        let Shape { n, m, q, atoms, .. } = shape;
        let (c, c_occ, nc) = (orbitals.c, orbitals.occ, orbitals.nc);
        let (o, n3) = (nc + orbitals.a, 3 * atoms);
        let (m1, store) = (cross.m1, &*stores.store);
        let (manager, dims) = (passes.manager, passes.dims);
        let bases = (passes.basis, passes.aux);
        let held = &mut *passes.held;
        let PassTenants {
            pass,
            h_minus,
            reads,
        } = self.pass_tenants(o);
        let Vectors {
            d_c, d_cl, v1, v3, ..
        } = reads.vectors;
        let cut = if o < m { o } else { m - 1 };
        let (three_minus, rest) = h_minus.split_at_mut(n3 * n3);
        let (coulomb_minus, exchange_minus) = rest.split_at_mut(n3 * n3);
        let exchange_minus = &mut exchange_minus[..n3 * n3];
        let sides = q * nc * o;
        let pairs = [
            [(v1, reads.d_core), (d_c, reads.d_act_l)],
            [(v3, reads.d_core_l), (d_cl, reads.d_act)],
        ];
        let [first_pairs, second_pairs] = pairs;
        for (sign, outputs, (columns, pass_pairs)) in [
            (1.0, 0, (0..cut, first_pairs)),
            (-1.0, 1, (cut..m, second_pairs)),
        ] {
            let (three, coulomb, exchange) = if outputs == 0 {
                (
                    &mut *into.three_center,
                    &mut *into.cross_coulomb,
                    &mut *into.cross_exchange,
                )
            } else {
                (&mut *three_minus, &mut *coulomb_minus, &mut *exchange_minus)
            };
            let pair = cross_sides(&reads, orbitals, slabs, shape, sign, cross.with_base);
            if pair.is_none() {
                coulomb.fill(0.0);
                exchange.fill(0.0);
            }
            let cross = pair
                .as_ref()
                .map(|(pairs, count)| (m1, &pairs[..*count], [coulomb, exchange]));
            manager.hessian(
                dims,
                Bases::new(bases.0, bases.1),
                held,
                pass,
                &pass_pairs,
                Store::new(
                    &store[q * o * columns.start..q * o * columns.end],
                    c_occ,
                    part(&c, n * columns.start, n * columns.len()),
                    -1.0,
                ),
                HessianInto {
                    three_center: three,
                    exchange: None,
                    gradient: None,
                    cross,
                    localized: None,
                },
            )?;
            // P₋'s side takes −c′: r[P₊] − r[P₋] = 2 r′ to the last term.
            slabs.side[..sides].iter_mut().for_each(|v| *v = -*v);
        }
        Ok(())
    }

    /// Step 5's end: the second pass's pieces added to the first's, its
    /// exchange subtracted.
    pub(super) fn add_second_pass(&mut self, into: &mut Pieces<'_>) {
        let n3 = 3 * self.shape.atoms;
        let h_minus = &rotation_of(&mut self.rotation).h_minus;
        let (three_minus, rest) = h_minus.split_at(n3 * n3);
        let (coulomb_minus, exchange_minus) = rest.split_at(n3 * n3);
        let exchange_minus = &exchange_minus[..n3 * n3];
        for (into, minus_piece, sign) in [
            (&mut *into.three_center, three_minus, 1.0),
            (&mut *into.cross_coulomb, coulomb_minus, 1.0),
            (&mut *into.cross_exchange, exchange_minus, -1.0),
        ] {
            for (x, y) in into.iter_mut().zip(minus_piece) {
                *x += sign * y;
            }
        }
    }

    /// The sides' slabs' host ends home again.
    pub(super) fn slabs_home(&mut self, slabs: Slabs<'a>) {
        let Slabs {
            side,
            partner_side,
            base_side,
            base_partner_side,
        } = slabs;
        self.h_side = Some(side);
        self.h_partner_side = Some(partner_side);
        let rotation = rotation_of(&mut self.rotation);
        rotation.h_base_side = Some(base_side);
        rotation.h_base_partner_side = Some(base_partner_side);
    }
}
