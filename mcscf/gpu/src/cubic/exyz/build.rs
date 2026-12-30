//! Builds the five pieces of eq. exyz's connection terms.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_recipes::Parity;

use super::{
    Columns, Connection, GPU0, Orbitals, Overlaps, Pair, PairScratch, Shape, Tenants,
    outside_zeroed, pair_connection, products_gram, splits, to_ao, turned,
};
use crate::exy::occupied_rdms;
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32, home};

impl Tenants<'_> {
    /// The pieces into `into` (the module's table) at the orbitals `c`,
    /// `n_ao × n_mo` on gpu0, the generalized Fock at the density `fock`,
    /// `n_mo²` on gpu0 (`fock::Matrices::generalized`'s form), and the
    /// density's active `(γ, Γ, ω)` on the host (`gamma` `n_act²`,
    /// `gamma2` `n_act⁴`), the form of [`crate::gradient`]'s functional.
    /// `s_x` is the overlap's first derivatives by every coordinate, `3
    /// n_atom n_ao²` on the host
    /// (`fb_integrals_host::one_electron_derivative::overlap_derivative_into`
    /// over every atom), and `fock_x` F\[I^(z)\] of every coordinate at the
    /// same density, `3 n_atom n_mo²` on the host. On gpu0, `factor` is L, the
    /// fitted factor over (C, C) ([`fb_integrals::df_eri::EriManager::transform`]'s
    /// `(Q, p, q)` at `Q + n_aux (p + n_mo q)`), `h` the AO `T + V`, `n_ao²`,
    /// and `h_x` and `w_x` h^(z) and W^z of every coordinate, as
    /// [`crate::derivative::Tenants::integrals`] writes its `h` and `w`
    /// over every atom. `basis` is the orbital set, placed
    /// `primitive_normalized()`. Each piece holds the entries whose three
    /// indices are all in `coordinates`, every other entry zero: an
    /// entry reads only its own coordinates' S^x, F\[I^(z)\], h^(z) and
    /// W^z, so a set gives the whole tensor's entries over it.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        eq!(self.shape.n, basis.nao_sphe() as usize)
            && eq!(self.shape.atoms, basis.natoms() as usize),
        "the tenants were laid out for this basis"
    )]
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m),
        "n_act at least 1, the occupied orbitals within C's n_mo columns"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * self.shape.q * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!(self.shape.n.checked_mul(self.shape.n))
            && fits_i32!((self.shape.nc + self.shape.a).checked_pow(4)),
        "3 n_atom n_aux n_mo², n_ao² and n_occ⁴ are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.n * self.shape.m) && eq!(fock.len(), self.shape.m * self.shape.m),
        "C is n_ao × n_mo and F n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.a * self.shape.a) && eq!(gamma2.len(), self.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.atoms * self.shape.n * self.shape.n)
            && eq!(fock_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m),
        "S^x is 3 n_atom n_ao² and F[I^(z)] 3 n_atom n_mo²"
    )]
    #[debug_requires(
        eq!(factor.len(), self.shape.q * self.shape.m * self.shape.m)
            && eq!(h.len(), self.shape.n * self.shape.n)
            && eq!(h_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m)
            && eq!(w_x.len(), self.shape.q * h_x.len()),
        "L is n_aux n_mo², h n_ao², h^(z) 3 n_atom n_mo² and W 3 n_atom n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(into.third.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.fock_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_second.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.thrice.len(), (3 * self.shape.atoms).pow(3)),
        "each piece is (3 n_atom)³"
    )]
    #[debug_requires(
        coordinates.clone().is_sorted_by(|a, b| a < b)
            && coordinates.clone().all(|x| x < 3 * self.shape.atoms),
        "the coordinates are increasing and the molecule's"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn build(
        &mut self,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (c, fock): (Part<'_, f64>, Part<'_, f64>),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        (s_x, fock_x): (&[f64], &[f64]),
        (factor, h, h_x, w_x): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        coordinates: impl Iterator<Item = usize> + Clone,
        into: Connection<'_>,
    ) -> Status {
        let set = coordinates;
        // The extents the BLAS takes, each within the contracts' i32.
        let e = Blas::of(self.shape)?;
        let n3 = e.n3;
        let at = Point {
            gpu: held.gpu(GPU0),
            basis,
            orbitals: Orbitals {
                n: e.ni,
                m: e.mi,
                c,
            },
            fock,
            gamma,
            gamma2,
            omega,
            s_x,
            fock_x,
            factor,
            h,
            h_x,
            w_x,
        };
        let mut io = home(&mut self.h_io, "copies'");

        // 1. S^x = Cᵀ ∂S/∂x C, a coordinate at a time.
        io = self.overlaps(&at, &e, io)?;

        // 2. 𝒲 = sym F and 𝒲 S^x of every x; W = C 𝒲 Cᵀ for the host's
        //    `−⟨W, S^xyz⟩`, written into `fock_first`'s room until step 4
        //    writes that piece.
        io = self.weighted(&at, &e, io, into.fock_first)?;

        into.third.fill(0.0);
        // 3. 2 ⟨F, τ^xyz⟩: the pair-single part `3/2 tr(𝒲 S^xy S^z) − 5/4
        //    tr(𝒲 S^x S^z S^y)`, whose splits are the ⅜ and 5/16 terms (the
        //    triple product is unchanged reversed), then `−⟨W, S^xyz⟩`.
        io = self.third(&at, &e, set.clone(), io, into.third, into.fock_first)?;

        // 4. Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩, Φ^z up a coordinate at a time.
        io = self.fock_first(&at, &e, set.clone(), io, into.fock_first)?;

        // 5. D and Γ over the occupied orbitals, h in the MO basis, L's
        //    occupied block `(Q, i, j)` at `Q + n_aux (i + n_occ j)` and G.
        io = self.occupied_blocks(&at, &e, io)?;

        // 6. Z^z = Γ (L τ^z + τ^z L)_oo of every z, and H^z (the module's
        //    H[τ^z]) into the first n_occ columns of `raw`, then
        //    `⟨τ^xy, sym H^z⟩`.
        io = self.twice_second(&at, &e, set.clone(), io, into.twice_second)?;

        // 7. A y at a time: `M3^z = Σ_Q (L τ^y_occ) Z^z_Q` of every z into
        //    `products`, then its Gram matrix against τ_occ; and for each z
        //    H^(z)[τ^y] into `left`, then its Gram matrix. Step 3 is done
        //    with both stacks.
        for y in set.clone() {
            io = self.thrice_at(&at, &e, y, set.clone(), io, into.thrice)?;
            io = self.twice_first_at(&at, &e, y, set.clone(), io, into.twice_first)?;
        }
        splits(into.thrice, n3);
        splits(into.twice_first, n3);
        for piece in [
            into.third,
            into.fock_first,
            into.twice_first,
            into.twice_second,
            into.thrice,
        ] {
            outside_zeroed(piece, n3, set.clone());
        }
        self.h_io = Some(io);
        Ok(())
    }
}

/// [`Tenants::build`]'s extents, with those the BLAS takes as its 32-bit
/// arguments.
#[derive(Clone, Copy)]
struct Blas {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    /// The occupied orbitals, `nc + a`.
    o: usize,
    q: usize,
    /// The coordinates, `3 n_atom`.
    n3: usize,
    ni: i32,
    mi: i32,
    n3i: i32,
    oi: i32,
    qi: i32,
    /// `o²`.
    ooi: i32,
    /// `q o`.
    qoi: i32,
    /// `q m`.
    qmi: i32,
    /// `m o`.
    moi: i32,
    /// `m²`.
    mmi: i32,
}

impl Blas {
    /// The extents of `shape`.
    fn of(shape: Shape) -> Result<Self> {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
        } = shape;
        let (n3, o) = (3 * atoms, nc + a);
        let (ni, mi, n3i) = (as_i32(n)?, as_i32(m)?, as_i32(n3)?);
        let (oi, qi, ooi) = (as_i32(o)?, as_i32(q)?, as_i32(o * o)?);
        let (qoi, qmi, moi, mmi) = (
            as_i32(q * o)?,
            as_i32(q * m)?,
            as_i32(m * o)?,
            as_i32(m * m)?,
        );
        Ok(Self {
            n,
            m,
            nc,
            a,
            o,
            q,
            n3,
            ni,
            mi,
            n3i,
            oi,
            qi,
            ooi,
            qoi,
            qmi,
            moi,
            mmi,
        })
    }

    /// Where a piece keeps its entry (x, y, z).
    fn at(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.n3 + y) * self.n3 + z
    }

    /// [`turned`]'s extents.
    fn columns(&self) -> Columns {
        Columns {
            q: self.qi,
            m: self.mi,
            o: self.oi,
        }
    }

    /// `out = x`'s occupied block `(Q, i, j)` at `Q + n_aux (i + n_occ
    /// j)`, x `(Q, p, r)` at `Q + n_aux (p + n_mo r)`.
    fn occupied(
        &self,
        gpu: &GpuResources,
        x: &Part<'_, f64>,
        out: &mut PartMut<'_, f64>,
    ) -> Status {
        gpu.stream()
            .copy_2d(out, self.qoi, x, self.qmi, self.qoi, self.oi)
    }

    /// `out = scale X_oo Γ` over the pair index, `n_aux × n_occ²`.
    fn fold(
        &self,
        gpu: &GpuResources,
        scale: f64,
        x: &Part<'_, f64>,
        gamma_occ: &Part<'_, f64>,
        out: &mut PartMut<'_, f64>,
    ) -> Status {
        let (qi, ooi) = (self.qi, self.ooi);
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, scale, x, qi, gamma_occ, ooi, 0.0, out, qi,
        )
    }
}

/// What [`Tenants::build`] is given at its point: gpu0, the basis, C with
/// its BLAS extents, F, the density's active `(γ, Γ, ω)`, the host's S^x
/// and F\[I^(z)\] stacks, and L, the AO h, h^(z) and W^z on gpu0.
struct Point<'a> {
    gpu: &'a GpuResources,
    basis: &'a BasisSet,
    orbitals: Orbitals<'a>,
    fock: Part<'a, f64>,
    gamma: &'a [f64],
    gamma2: &'a [f64],
    omega: f64,
    s_x: &'a [f64],
    fock_x: &'a [f64],
    factor: Part<'a, f64>,
    h: Part<'a, f64>,
    h_x: Part<'a, f64>,
    w_x: Part<'a, f64>,
}

impl<'a> Tenants<'a> {
    /// `S^x = Cᵀ ∂S/∂x C` of every coordinate into `s_mo`.
    fn overlaps(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (gpu, c) = (at.gpu, at.orbitals.c);
        let Blas { n, m, .. } = *e;
        let (nn, mm) = (n * n, m * m);
        let (mut s_ao, mut half) = (whole(&mut self.s_ao), whole(&mut self.half));
        let mut s_mo = whole(&mut self.s_mo);
        for (x, sx) in at.s_x.chunks(nn).enumerate() {
            io[..nn].copy_from_slice(sx);
            io = turn_read!(gpu.stream().upload(&mut s_ao, io)?)?;
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &s_ao,
                (OP_N, &c),
                (1.0, 0.0),
                &mut half,
                &mut part_mut(&mut s_mo, x * mm, mm),
            )?;
        }
        Ok(io)
    }

    /// 𝒲 = sym F into `sym`, 𝒲 S^x of every x into `left`, and the
    /// host's `⟨W, S^xyz⟩` at `W = C 𝒲 Cᵀ` into `into`.
    fn weighted(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        mut io: PinnedScratch<'a, f64>,
        into: &mut [f64],
    ) -> Result<PinnedScratch<'a, f64>> {
        let gpu = at.gpu;
        let Blas { n, m, n3, mi, .. } = *e;
        let (nn, mm) = (n * n, m * m);
        let s = part(&self.s_mo, 0, n3 * mm);
        let (mut sym, mut left) = (whole(&mut self.sym), whole(&mut self.left));
        let (mut half, mut weight) = (whole(&mut self.half), whole(&mut self.weight));
        fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &at.fock, &mut sym)?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            as_i32(m * n3)?,
            mi,
            1.0,
            &sym,
            mi,
            &s,
            mi,
            0.0,
            &mut left,
            mi,
        )?;
        to_ao(gpu, at.orbitals, &part(&sym, 0, mm), &mut half, &mut weight)?;
        io = turn_read!(gpu.stream().download(io, &weight)?)?;
        overlap_cubic_into(at.basis, &io[..nn], into);
        Ok(io)
    }

    /// `2 ⟨F, τ^xyz⟩` into `third`, zeroed, over `set`: the pair-single
    /// part a z at a time, its splits, then less `w`, the host's `⟨W,
    /// S^xyz⟩`.
    fn third(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        set: impl Iterator<Item = usize> + Clone,
        mut io: PinnedScratch<'a, f64>,
        third: &mut [f64],
        w: &[f64],
    ) -> Result<PinnedScratch<'a, f64>> {
        let gpu = at.gpu;
        let Blas { n, m, n3, .. } = *e;
        let (nn, mm) = (n * n, m * m);
        let overlaps = Overlaps {
            m,
            n3,
            s: part(&self.s_mo, 0, n3 * mm),
        };
        let (mut l, mut half, mut weight) = (
            whole(&mut self.l),
            whole(&mut self.half),
            whole(&mut self.weight),
        );
        let (mut products, mut gram) = (whole(&mut self.products), whole(&mut self.gram));
        for z in set.clone() {
            let pz = part(&self.left, z * mm, mm);
            fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &pz, &mut l)?;
            to_ao(gpu, at.orbitals, &part(&l, 0, mm), &mut half, &mut weight)?;
            io = turn_read!(gpu.stream().download(io, &weight)?)?;
            let u = overlap_hessian(at.basis, &io[..nn]);
            // T[z, b, d] = tr(𝒲 S^z S^b S^d) at b + n3 d.
            products_gram(gpu, overlaps, &pz, &mut products, &mut gram)?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in set.clone() {
                for y in set.clone() {
                    third[e.at(x, y, z)] += 1.5 * u[x * n3 + y];
                }
            }
            for b in set.clone() {
                for d in set.clone() {
                    // −5/4 T[x, z′, y] with x = z, z′ = b, y = d.
                    third[e.at(z, d, b)] -= 1.25 * io[b + n3 * d];
                }
            }
        }
        splits(third, n3);
        for (t, w) in third.iter_mut().zip(w.iter()) {
            *t -= w;
        }
        Ok(io)
    }

    /// `Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩` into `out` over `set`, Φ^z up a
    /// coordinate at a time.
    fn fock_first(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        set: impl Iterator<Item = usize> + Clone,
        mut io: PinnedScratch<'a, f64>,
        out: &mut [f64],
    ) -> Result<PinnedScratch<'a, f64>> {
        let gpu = at.gpu;
        let Blas { m, n3, .. } = *e;
        let mm = m * m;
        let (mut raw, mut l) = (whole(&mut self.raw), whole(&mut self.l));
        for z in set.clone() {
            io[..mm].copy_from_slice(&at.fock_x[z * mm..(z + 1) * mm]);
            io = turn_read!(gpu.stream().upload(&mut raw, io)?)?;
            fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &part(&raw, 0, mm), &mut l)?;
            io = pair_connection(
                gpu,
                at.basis,
                Pair {
                    n: e.n,
                    c: at.orbitals.c,
                    overlaps: Overlaps {
                        m,
                        n3,
                        s: part(&self.s_mo, 0, n3 * mm),
                    },
                    phi: part(&l, 0, mm),
                },
                PairScratch {
                    half: &mut whole(&mut self.half),
                    weight: &mut whole(&mut self.weight),
                    products: &mut whole(&mut self.products),
                    gram: &mut whole(&mut self.gram),
                },
                io,
                &mut self.h_pair,
            )?;
            for x in set.clone() {
                for y in set.clone() {
                    out[e.at(x, y, z)] = 2.0 * self.h_pair[x + n3 * y];
                }
            }
        }
        splits(out, n3);
        Ok(io)
    }

    /// D and Γ over the occupied orbitals up, h into the MO basis, and
    /// L's occupied block and `G = L_oo Γ`.
    fn occupied_blocks(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (gpu, c) = (at.gpu, at.orbitals.c);
        let Blas {
            n, m, nc, a, o, q, ..
        } = *e;
        let (oo, qoo) = (o * o, q * o * o);
        let (mut d_occ, mut gamma_occ) = (whole(&mut self.d_occ), whole(&mut self.gamma_occ));
        let (mut half, mut h_mo) = (whole(&mut self.half), whole(&mut self.h_mo));
        let (mut b_oo, mut g_fit) = (whole(&mut self.b_oo), whole(&mut self.g_fit));
        {
            let (d_host, rest) = io.split_at_mut(oo);
            occupied_rdms(
                (nc, a),
                (at.gamma, at.gamma2, at.omega),
                (d_host, &mut rest[..o.pow(4)], &mut self.h_raw),
            );
        }
        io = turn_read!(gpu.stream().upload(&mut d_occ, io)?)?;
        io.copy_within(oo..oo + o.pow(4), 0);
        io = turn_read!(gpu.stream().upload(&mut gamma_occ, io)?)?;
        fb_recipes::congruence(
            gpu,
            (m, n, n, m),
            (OP_T, &c),
            &at.h,
            (OP_N, &c),
            (1.0, 0.0),
            &mut half,
            &mut h_mo,
        )?;
        e.occupied(gpu, &at.factor, &mut b_oo)?;
        let gamma = part(&gamma_occ, 0, gamma_occ.len());
        e.fold(gpu, 1.0, &part(&b_oo, 0, qoo), &gamma, &mut g_fit)?;
        Ok(io)
    }

    /// `Z^z = Γ (L τ^z + τ^z L)_oo` of every z of `set` into `zs`, and
    /// `Σ_(xy|z) ℰ^(2)[I; τ^xy, τ^z]` into `out`, H^z through the first
    /// `n_occ` columns of `raw`.
    fn twice_second(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        set: impl Iterator<Item = usize> + Clone,
        mut io: PinnedScratch<'a, f64>,
        out: &mut [f64],
    ) -> Result<PinnedScratch<'a, f64>> {
        let gpu = at.gpu;
        let Blas {
            m,
            o,
            q,
            n3,
            mi,
            oi,
            ..
        } = *e;
        let (qoi, qmi) = (e.qoi, e.qmi);
        let (mm, qoo) = (m * m, q * o * o);
        let overlaps = Overlaps {
            m,
            n3,
            s: part(&self.s_mo, 0, n3 * mm),
        };
        let gamma = part(&self.gamma_occ, 0, self.gamma_occ.len());
        let (h_mo, d_occ) = (
            part(&self.h_mo, 0, self.h_mo.len()),
            part(&self.d_occ, 0, self.d_occ.len()),
        );
        let g_fit = part(&self.g_fit, 0, self.g_fit.len());
        let (mut lt, mut zs) = (whole(&mut self.lt), whole(&mut self.zs));
        let (mut half, mut raw, mut l) = (
            whole(&mut self.half),
            whole(&mut self.raw),
            whole(&mut self.l),
        );
        let (mut weight, mut products, mut gram) = (
            whole(&mut self.weight),
            whole(&mut self.products),
            whole(&mut self.gram),
        );
        for z in set.clone() {
            let sz = part(&overlaps.s, z * mm, mm);
            turned(gpu, e.columns(), &at.factor, &sz, &mut lt)?;
            let mut z_z = part_mut(&mut zs, z * qoo, qoo);
            e.fold(gpu, 2.0, &part(&lt, 0, qoo), &gamma, &mut z_z)?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, -0.5, &h_mo, mi, &sz, mi, 0.0, &mut half, mi,
            )?;
            gpu.stream().zero(&mut raw)?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, oi, 2.0, &half, mi, &d_occ, oi, 0.0, &mut raw, mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, mi, oi, qoi, 2.0, &lt, qoi, &g_fit, qoi, 1.0, &mut raw, mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                qoi,
                2.0,
                &at.factor,
                qmi,
                &part(&zs, z * qoo, qoo),
                qoi,
                1.0,
                &mut raw,
                mi,
            )?;
            fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &part(&raw, 0, mm), &mut l)?;
            io = pair_connection(
                gpu,
                at.basis,
                Pair {
                    n: e.n,
                    c: at.orbitals.c,
                    overlaps,
                    phi: part(&l, 0, mm),
                },
                PairScratch {
                    half: &mut half,
                    weight: &mut weight,
                    products: &mut products,
                    gram: &mut gram,
                },
                io,
                &mut self.h_pair,
            )?;
            for x in set.clone() {
                for y in set.clone() {
                    out[e.at(x, y, z)] = self.h_pair[x + n3 * y];
                }
            }
        }
        splits(out, n3);
        Ok(io)
    }

    /// `ℰ^(3)[I; τ^x, τ^y, τ^z]`'s entries at `y` into `out` over `set`,
    /// before the splits: `L τ^y_occ` into `lt`, `M3^z = Σ_Q (L τ^y_occ)
    /// Z^z_Q` of every z into `products`, and its Gram matrix against
    /// τ_occ.
    fn thrice_at(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        y: usize,
        set: impl Iterator<Item = usize> + Clone,
        mut io: PinnedScratch<'a, f64>,
        out: &mut [f64],
    ) -> Result<PinnedScratch<'a, f64>> {
        let gpu = at.gpu;
        let Blas {
            m,
            o,
            q,
            n3,
            mi,
            n3i,
            ..
        } = *e;
        let (qoi, moi, mmi) = (e.qoi, e.moi, e.mmi);
        let (mm, qoo) = (m * m, q * o * o);
        let s = part(&self.s_mo, 0, n3 * mm);
        let sy = part(&s, y * mm, mm);
        let (mut lt, mut products, mut gram) = (
            whole(&mut self.lt),
            whole(&mut self.products),
            whole(&mut self.gram),
        );
        turned(gpu, e.columns(), &at.factor, &sy, &mut lt)?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            as_i32(o * n3)?,
            qoi,
            1.0,
            &lt,
            qoi,
            &part(&self.zs, 0, n3 * qoo),
            qoi,
            0.0,
            &mut products,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            moi,
            -1.0,
            &s,
            mmi,
            &part(&products, 0, n3 * m * o),
            moi,
            0.0,
            &mut gram,
            n3i,
        )?;
        io = turn_read!(gpu.stream().download(io, &gram)?)?;
        for x in set.clone() {
            for z in set.clone() {
                out[e.at(x, y, z)] = io[x + n3 * z];
            }
        }
        Ok(io)
    }

    /// `ℰ^(2)[I^(z); τ^x, τ^y]`'s entries at `y` into `out` over `set`,
    /// before the splits: H^(z)\[τ^y\] of every z into `left`, at
    /// [`Self::thrice_at`]'s `lt`, and its Gram matrix against τ_occ.
    fn twice_first_at(
        &mut self,
        at: &Point<'_>,
        e: &Blas,
        y: usize,
        set: impl Iterator<Item = usize> + Clone,
        mut io: PinnedScratch<'a, f64>,
        out: &mut [f64],
    ) -> Result<PinnedScratch<'a, f64>> {
        let gpu = at.gpu;
        let Blas { m, o, n3, n3i, .. } = *e;
        let (moi, mmi) = (e.moi, e.mmi);
        for z in set.clone() {
            self.derivative_columns(at, e, y, z)?;
        }
        let s = part(&self.s_mo, 0, n3 * m * m);
        let mut gram = whole(&mut self.gram);
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            moi,
            -0.5,
            &s,
            mmi,
            &part(&self.left, 0, n3 * m * o),
            moi,
            0.0,
            &mut gram,
            n3i,
        )?;
        io = turn_read!(gpu.stream().download(io, &gram)?)?;
        for x in set.clone() {
            for z in set.clone() {
                out[e.at(x, y, z)] = io[x + n3 * z];
            }
        }
        Ok(io)
    }

    /// H^(z)\[τ^y\] into `left`'s block z, `n_mo × n_occ`: H at h^(z)
    /// and at each factor L → W^z in turn, at [`Self::thrice_at`]'s `lt`.
    fn derivative_columns(&mut self, at: &Point<'_>, e: &Blas, y: usize, z: usize) -> Status {
        let gpu = at.gpu;
        let Blas {
            m, o, q, mi, oi, ..
        } = *e;
        let (qoi, qmi) = (e.qoi, e.qmi);
        let (mm, qoo) = (m * m, q * o * o);
        let sy = part(&self.s_mo, y * mm, mm);
        let gamma = part(&self.gamma_occ, 0, self.gamma_occ.len());
        let (mut w_oo, mut g_w) = (whole(&mut self.w_oo), whole(&mut self.g_w));
        let (mut wt, mut zw, mut half) = (
            whole(&mut self.wt),
            whole(&mut self.zw),
            whole(&mut self.half),
        );
        let (d_occ, g_fit) = (
            part(&self.d_occ, 0, self.d_occ.len()),
            part(&self.g_fit, 0, self.g_fit.len()),
        );
        let lt = part(&self.lt, 0, self.lt.len());
        let wz = part(&at.w_x, z * q * mm, q * mm);
        e.occupied(gpu, &wz, &mut w_oo)?;
        e.fold(gpu, 1.0, &part(&w_oo, 0, qoo), &gamma, &mut g_w)?;
        turned(gpu, e.columns(), &wz, &sy, &mut wt)?;
        e.fold(gpu, 2.0, &part(&wt, 0, qoo), &gamma, &mut zw)?;
        let mut m1 = part_mut(&mut self.left, z * m * o, m * o);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            oi,
            mi,
            -0.5,
            &part(&at.h_x, z * mm, mm),
            mi,
            &sy,
            mi,
            0.0,
            &mut half,
            mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, oi, 2.0, &half, mi, &d_occ, oi, 0.0, &mut m1, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, oi, qoi, 2.0, &wt, qoi, &g_fit, qoi, 1.0, &mut m1, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, oi, qoi, 2.0, &lt, qoi, &g_w, qoi, 1.0, &mut m1, mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            qoi,
            2.0,
            &wz,
            qmi,
            &part(&self.zs, y * qoo, qoo),
            qoi,
            1.0,
            &mut m1,
            mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, oi, qoi, 2.0, &at.factor, qmi, &zw, qoi, 1.0, &mut m1, mi,
        )
    }
}
