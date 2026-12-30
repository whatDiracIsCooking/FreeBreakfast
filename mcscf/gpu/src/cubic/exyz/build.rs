//! Builds the five pieces of eq. exyz's connection terms.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_recipes::Parity;

use super::{
    Connection, GPU0, Shape, Tenants, outside_zeroed, pair_connection, products_gram, splits,
    to_ao, turned,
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
        reason = "the point, the density, the integrals and the pieces"
    )]
    #[expect(clippy::too_many_lines, reason = "the pieces, step by step")]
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
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
        } = self.shape;
        let set = coordinates;
        let (n3, o) = (3 * atoms, nc + a);
        let (mm, nn, oo, qoo) = (m * m, n * n, o * o, q * o * o);
        let Tenants {
            s_mo,
            left,
            products,
            s_ao,
            half,
            weight,
            raw,
            sym,
            l,
            h_mo,
            gram,
            d_occ,
            gamma_occ,
            b_oo,
            g_fit,
            w_oo,
            g_w,
            zs,
            zw,
            lt,
            wt,
            h_raw,
            h_pair: pair,
            h_io,
            ..
        } = self;
        let (mut s_mo, mut left, mut products) = (whole(s_mo), whole(left), whole(products));
        let (mut s_ao, mut half, mut weight) = (whole(s_ao), whole(half), whole(weight));
        let (mut raw, mut sym, mut l, mut gram) = (whole(raw), whole(sym), whole(l), whole(gram));
        let (mut h_mo, mut d_occ, mut gamma_occ) = (whole(h_mo), whole(d_occ), whole(gamma_occ));
        let (mut b_oo, mut g_fit, mut w_oo, mut g_w) =
            (whole(b_oo), whole(g_fit), whole(w_oo), whole(g_w));
        let (mut zs, mut zw, mut lt, mut wt) = (whole(zs), whole(zw), whole(lt), whole(wt));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, n3i) = (as_i32(n)?, as_i32(m)?, as_i32(n3)?);
        let (oi, qi, ooi) = (as_i32(o)?, as_i32(q)?, as_i32(oo)?);
        let (qoi, qmi, moi, mmi) = (as_i32(q * o)?, as_i32(q * m)?, as_i32(m * o)?, as_i32(mm)?);
        let gpu = held.gpu(GPU0);
        let mut io = home(h_io, "copies'");
        let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;

        // 1. S^x = Cᵀ ∂S/∂x C, a coordinate at a time.
        for (x, sx) in s_x.chunks(nn).enumerate() {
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
        let s = part(&s_mo, 0, n3 * mm);

        // 2. 𝒲 = sym F and 𝒲 S^x of every x; W = C 𝒲 Cᵀ for the host's
        //    `−⟨W, S^xyz⟩`, written into `fock_first`'s room until step 4
        //    writes that piece.
        fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &fock, &mut sym)?;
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
        to_ao(
            gpu,
            (ni, mi),
            (&c, &part(&sym, 0, mm)),
            &mut half,
            &mut weight,
        )?;
        io = turn_read!(gpu.stream().download(io, &weight)?)?;
        overlap_cubic_into(basis, &io[..nn], into.fock_first);

        into.third.fill(0.0);
        // 3. 2 ⟨F, τ^xyz⟩: the pair-single part `3/2 tr(𝒲 S^xy S^z) − 5/4
        //    tr(𝒲 S^x S^z S^y)`, whose splits are the ⅜ and 5/16 terms (the
        //    triple product is unchanged reversed), then `−⟨W, S^xyz⟩`.
        for z in set.clone() {
            let pz = part(&left, z * mm, mm);
            fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &pz, &mut l)?;
            to_ao(
                gpu,
                (ni, mi),
                (&c, &part(&l, 0, mm)),
                &mut half,
                &mut weight,
            )?;
            io = turn_read!(gpu.stream().download(io, &weight)?)?;
            let u = overlap_hessian(basis, &io[..nn]);
            // T[z, b, d] = tr(𝒲 S^z S^b S^d) at b + n3 d.
            products_gram(gpu, (m, n3), (&pz, &s), &mut products, &mut gram)?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in set.clone() {
                for y in set.clone() {
                    into.third[at(x, y, z)] += 1.5 * u[x * n3 + y];
                }
            }
            for b in set.clone() {
                for d in set.clone() {
                    // −5/4 T[x, z′, y] with x = z, z′ = b, y = d.
                    into.third[at(z, d, b)] -= 1.25 * io[b + n3 * d];
                }
            }
        }
        splits(into.third, n3);
        for (t, w) in into.third.iter_mut().zip(into.fock_first.iter()) {
            *t -= w;
        }

        // 4. Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩, Φ^z up a coordinate at a time.
        for z in set.clone() {
            io[..mm].copy_from_slice(&fock_x[z * mm..(z + 1) * mm]);
            io = turn_read!(gpu.stream().upload(&mut raw, io)?)?;
            fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &part(&raw, 0, mm), &mut l)?;
            io = pair_connection(
                gpu,
                basis,
                (n, m, n3),
                (&c, &s, &part(&l, 0, mm)),
                (&mut half, &mut weight, &mut products, &mut gram),
                io,
                pair,
            )?;
            for x in set.clone() {
                for y in set.clone() {
                    into.fock_first[at(x, y, z)] = 2.0 * pair[x + n3 * y];
                }
            }
        }
        splits(into.fock_first, n3);

        // 5. D and Γ over the occupied orbitals, h in the MO basis, L's
        //    occupied block `(Q, i, j)` at `Q + n_aux (i + n_occ j)` and G.
        {
            let (d_host, rest) = io.split_at_mut(oo);
            occupied_rdms(
                (nc, a),
                (gamma, gamma2, omega),
                (d_host, &mut rest[..o.pow(4)], h_raw),
            );
        }
        io = turn_read!(gpu.stream().upload(&mut d_occ, io)?)?;
        io.copy_within(oo..oo + o.pow(4), 0);
        io = turn_read!(gpu.stream().upload(&mut gamma_occ, io)?)?;
        fb_recipes::congruence(
            gpu,
            (m, n, n, m),
            (OP_T, &c),
            &h,
            (OP_N, &c),
            (1.0, 0.0),
            &mut half,
            &mut h_mo,
        )?;
        let occupied = |gpu: &GpuResources, x: &Part<'_, f64>, out: &mut PartMut<'_, f64>| {
            gpu.stream().copy_2d(out, qoi, x, qmi, qoi, oi)
        };
        // `out = scale X_oo Γ` over the pair index, `n_aux × n_occ²`.
        let fold =
            |gpu: &GpuResources, scale: f64, x: &Part<'_, f64>, out: &mut PartMut<'_, f64>| {
                gpu.gemm(
                    OP_N, OP_N, qi, ooi, ooi, scale, x, qi, &gamma_occ, ooi, 0.0, out, qi,
                )
            };
        occupied(gpu, &factor, &mut b_oo)?;
        fold(gpu, 1.0, &part(&b_oo, 0, qoo), &mut g_fit)?;

        // 6. Z^z = Γ (L τ^z + τ^z L)_oo of every z, and H^z (the module's
        //    H[τ^z]) into the first n_occ columns of `raw`, then
        //    `⟨τ^xy, sym H^z⟩`.
        for z in set.clone() {
            let sz = part(&s, z * mm, mm);
            turned(gpu, (qi, mi, oi), (&factor, &sz), &mut lt)?;
            let mut z_z = part_mut(&mut zs, z * qoo, qoo);
            fold(gpu, 2.0, &part(&lt, 0, qoo), &mut z_z)?;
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
                &factor,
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
                basis,
                (n, m, n3),
                (&c, &s, &part(&l, 0, mm)),
                (&mut half, &mut weight, &mut products, &mut gram),
                io,
                pair,
            )?;
            for x in set.clone() {
                for y in set.clone() {
                    into.twice_second[at(x, y, z)] = pair[x + n3 * y];
                }
            }
        }
        splits(into.twice_second, n3);

        // 7. A y at a time: `M3^z = Σ_Q (L τ^y_occ) Z^z_Q` of every z into
        //    `products`, then its Gram matrix against τ_occ; and for each z
        //    H^(z)[τ^y] into `left`, then its Gram matrix. Step 3 is done
        //    with both stacks.
        for y in set.clone() {
            let sy = part(&s, y * mm, mm);
            turned(gpu, (qi, mi, oi), (&factor, &sy), &mut lt)?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                as_i32(o * n3)?,
                qoi,
                1.0,
                &lt,
                qoi,
                &part(&zs, 0, n3 * qoo),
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
                    into.thrice[at(x, y, z)] = io[x + n3 * z];
                }
            }
            for z in set.clone() {
                let wz = part(&w_x, z * q * mm, q * mm);
                occupied(gpu, &wz, &mut w_oo)?;
                fold(gpu, 1.0, &part(&w_oo, 0, qoo), &mut g_w)?;
                turned(gpu, (qi, mi, oi), (&wz, &sy), &mut wt)?;
                fold(gpu, 2.0, &part(&wt, 0, qoo), &mut zw)?;
                let mut m1 = part_mut(&mut left, z * m * o, m * o);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    mi,
                    oi,
                    mi,
                    -0.5,
                    &part(&h_x, z * mm, mm),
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
                    &part(&zs, y * qoo, qoo),
                    qoi,
                    1.0,
                    &mut m1,
                    mi,
                )?;
                gpu.gemm(
                    OP_T, OP_N, mi, oi, qoi, 2.0, &factor, qmi, &zw, qoi, 1.0, &mut m1, mi,
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                moi,
                -0.5,
                &s,
                mmi,
                &part(&left, 0, n3 * m * o),
                moi,
                0.0,
                &mut gram,
                n3i,
            )?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in set.clone() {
                for z in set.clone() {
                    into.twice_first[at(x, y, z)] = io[x + n3 * z];
                }
            }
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
        *h_io = Some(io);
        Ok(())
    }
}
