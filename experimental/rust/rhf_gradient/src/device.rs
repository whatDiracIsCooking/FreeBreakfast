//! The device half of the gradient: everything that reads the fit, on one
//! GPU. `src/gradient/df_rhf.cpp`'s two-electron part, step for step:
//!
//! - **The metric's factor.** `M = L Lᵀ` by `GpuResources::cholesky`, from
//!   the host's `(P|Q)`; `M⁻¹` is only ever applied as two solves by L.
//! - **Coulomb.** `u = B vec D` (gemv; B the `fb-steps` run's fitted
//!   tensor, `B = L⁻¹ (P|mn)`), `d = L⁻ᵀ u = M⁻¹ (P|mn) D_mn` (trsm), then
//!   `Γᴶ = d ⊗ vec D` (a rank-one gemm) and `Wᴶ = -½ d dᵀ`.
//! - **Exchange.** `c_P,ij = (L⁻ᵀ B_ij)_P` over the occupied orbitals (a
//!   gemm, a strided-batched gemm and a trsm), its back-transform
//!   `Y_P,in = Σ_j c_P,ij C_nj` (a gemm), `Γᴷ_Pnm = -2 Σ_i Y_P,in C_mi` (a
//!   strided-batched gemm) and `Wᴷ = c cᵀ` (a gemm).
//! - **(mn|P)'s derivative.** Γ carried to the Cartesian AOs on all three
//!   indices (three gemms), then FelizJueves's `geri3<la, lb, lP>`, one
//!   launch per class, each thread adding atomically into one `n_atom × 3`
//!   G. The bra records are `fb-integrals-sys`'s `mmd_records`, formed on
//!   the device from the shell table; the cells are written on the host.
//!
//! `Wᴶ` and `Wᴷ` come back to the host, whose `(P|Q)` derivative contracts
//! them ([`crate::host::metric_gradient`]).

use std::ffi::c_void;

use fb_basis::{BasisSet, spherical_transform_matrix};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{
    CHOLESKY_TILE, DeviceSlice, DeviceSliceMut, GpuResources, PartMut, Stream, part, part_mut,
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_integrals_sys::{RECORD_F64_FIELDS, RECORD_I32_FIELDS, mmd_records};
use fb_steps::{EriDims, for_each_pair};
use rayon::prelude::*;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// The fields of one cell: the pair's record range, the aux shell's,
/// off_a, off_b, off_p, atom_a, atom_b, atom_p.
const CELL_FIELDS: usize = 10;
/// The fields of one aux record: the centre, the exponent, the weight.
const AUX_FIELDS: usize = 5;

unsafe extern "C" {
    /// `kernels/launch.cu`.
    fn fb_rhf_gradient_three_center_class(
        stream: *mut c_void,
        la: i32,
        lb: i32,
        lp: i32,
        n_bra_rec: i32,
        bra: *const f64,
        n_aux_rec: i32,
        aux: *const f64,
        n_cell: i32,
        cells: *const i32,
        n_ao: i32,
        n_aux: i32,
        n_atom: i32,
        gamma: *const f64,
        g: *mut f64,
    ) -> i32;
}

/// The device's share of the gradient: the three-centre halves of the
/// Coulomb and exchange terms, `n_atom × 3`, and the two metric weights
/// the host contracts with `d(P|Q)/dR`, `naux_sph²` column-major.
pub struct TwoElectron {
    /// `Σ Γ d(mn|P)/dR`.
    pub eri3: Eri3,
    /// `Wᴶ = -½ d dᵀ`.
    pub w_coulomb: Vec<f64>,
    /// `Wᴷ = c cᵀ`.
    pub w_exchange: Vec<f64>,
    /// Each stage's wall time, in order, each ending at a host wait.
    pub stages: Vec<(&'static str, std::time::Duration)>,
}

/// The three-centre half, `n_atom × 3`.
pub enum Eri3 {
    /// Coulomb's and exchange's apart, `Σ Γᴶ d(mn|P)/dR` and
    /// `Σ Γᴷ d(mn|P)/dR`: two `geri3` passes.
    Split {
        /// `Σ Γᴶ d(mn|P)/dR`.
        coulomb: Vec<f64>,
        /// `Σ Γᴷ d(mn|P)/dR`.
        exchange: Vec<f64>,
    },
    /// Their sum, `Σ (Γᴶ + Γᴷ) d(mn|P)/dR`: one pass.
    Fused(Vec<f64>),
}

/// What [`two_electron`] reads.
pub struct Inputs<'a> {
    /// The orbital basis, placed and `primitive_normalized()`.
    pub basis: &'a BasisSet,
    /// The aux basis, likewise.
    pub aux: &'a BasisSet,
    /// The ERI's dimensions over the two (`fb-steps`' `dims.eri`).
    pub dims: &'a EriDims,
    /// B as the ERI step leaves it: `naux` rows of `n_col` pair columns.
    pub b_packed: &'a [f64],
    /// The spherical metric `(P|Q)`, `naux²` column-major.
    pub metric: &'a [f64],
    /// The orbitals, `nao²` column-major, occupied first.
    pub c: &'a [f64],
    /// The occupied orbitals.
    pub nocc: usize,
    /// `D = 2 C_occ C_occᵀ`, `nao²`.
    pub d: &'a [f64],
}

/// B's dense `naux × nao²` tensor on the device, element `(P, m, n)` at
/// `P + naux (m + nao n)`, both halves of each pair written: each run of
/// `(m, n)` columns unpacked
/// on the host straight into one reused pinned buffer, then uploaded, so
/// no dense host copy and no pinned buffer of B's size is ever made.
fn upload_b(budget: &Mem, stream: &Stream, x: &Inputs<'_>) -> Result<DeviceBuf<f64>> {
    /// The pinned chunk, in doubles (128 MiB).
    const CHUNK: usize = 1 << 24;
    let nao = x.basis.nao_sphe() as usize;
    let naux = x.dims.n_aux;
    let n_col = x.dims.n_col;
    let col_of = b_columns(x);
    let mut dev = device::<f64>(budget, naux * nao * nao, "B")?;
    let per = (CHUNK / naux).max(1);
    let mut host = pinned::<f64>(budget, per * naux, "B's staging")?;
    for first in (0..nao * nao).step_by(per) {
        let count = per.min(nao * nao - first);
        host[..count * naux]
            .par_chunks_mut(naux)
            .zip(col_of[first..first + count].par_iter())
            .for_each(|(out, &col)| {
                for (p, v) in out.iter_mut().enumerate() {
                    *v = x.b_packed[p * n_col + col];
                }
            });
        let mut dst = part_mut(&mut dev, first * naux, count * naux);
        host = stream.upload(&mut dst, host)?.sync()?;
    }
    Ok(dev)
}

/// The column of B each `(m, n)` reads, at `m + nao n`.
fn b_columns(x: &Inputs<'_>) -> Vec<usize> {
    let nao = x.basis.nao_sphe() as usize;
    let n_col = x.dims.n_col;
    // The column of each (m, n), from the ERI step's pair layout
    // (fb-integrals' pass.rs, pair_columns): classes in order, each class's
    // pairs in for_each_pair's order, each pair's (a, b) a-major.
    let mut first_col = Vec::with_capacity(x.dims.classes.len());
    let mut at = 0;
    for c in &x.dims.classes {
        first_col.push(at);
        at += c.n_pair * c.sph();
    }
    assert_eq!(at, n_col, "the classes' columns are B's");
    let mut filled = vec![0usize; x.dims.classes.len()];
    let mut col_of = vec![usize::MAX; nao * nao];
    for_each_pair(x.basis, |la, lb, bra, ket| {
        let c = x
            .dims
            .classes
            .iter()
            .position(|k| (k.la, k.lb) == (la, lb))
            .expect("every pair's class is counted");
        let (na, nb) = ((2 * la + 1) as usize, (2 * lb + 1) as usize);
        let oa = x.basis.ao_offset_sphe(bra) as usize;
        let ob = x.basis.ao_offset_sphe(ket) as usize;
        let mut col = first_col[c] + filled[c] * x.dims.classes[c].sph();
        for ia in 0..na {
            for ib in 0..nb {
                col_of[(oa + ia) + nao * (ob + ib)] = col;
                col_of[(ob + ib) + nao * (oa + ia)] = col;
                col += 1;
            }
        }
        filled[c] += 1;
    });
    col_of
}

/// Where the device half allocates: one device, each allocation checked
/// against what is free on it at that moment. A `fb-core-gpu` ledger
/// counts every byte it ever charged, freed or not, so each allocation
/// takes a ledger of its own, whose caps are read then: freeing B before Γ
/// is allocated then counts.
pub struct Mem {
    /// The device.
    pub physical: i32,
}

impl Mem {
    /// A ledger over the device's memory as it is now.
    fn ledger(&self) -> Result<Ledger> {
        let caps = Caps::read(&[self.physical], &[None], None, Backing::Real)?;
        Ok(Ledger::new(caps, Backing::Real, vec![self.physical], false))
    }
}

/// `len` elements on the device, or an error naming `what` when they do not
/// fit what is free (the budget hands out an empty buffer past its cap).
fn device<T: Plain>(mem: &Mem, len: usize, what: &str) -> Result<DeviceBuf<T>> {
    let ledger = mem.ledger()?;
    let buf = ledger.budget("rhf_gradient").device::<T>(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} bytes of device memory are past the card's free memory",
            len * size_of::<T>()
        )));
    }
    Ok(buf)
}

/// `len` pinned host elements, likewise.
fn pinned<T: Plain>(mem: &Mem, len: usize, what: &str) -> Result<PinnedBuf<T>> {
    let ledger = mem.ledger()?;
    let buf = ledger.budget("rhf_gradient").pinned::<T>(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} bytes of pinned host memory are past the host's",
            len * size_of::<T>()
        )));
    }
    Ok(buf)
}

/// `data` on device 0, uploaded on `stream` and waited for.
fn upload<T: Plain>(budget: &Mem, stream: &Stream, data: &[T]) -> Result<DeviceBuf<T>> {
    let mut host = pinned::<T>(budget, data.len(), "an upload's staging")?;
    host.copy_from_slice(data);
    let mut dev = device::<T>(budget, data.len(), "an upload")?;
    drop(stream.upload(&mut dev, host)?.sync()?);
    Ok(dev)
}

/// `dev` downloaded on `stream`, after everything enqueued before it.
fn download<T: Plain>(budget: &Mem, stream: &Stream, dev: &impl DeviceSlice<T>) -> Result<Vec<T>> {
    let host = pinned::<T>(budget, dev.len(), "a download's staging")?;
    Ok(stream.download(host, dev)?.sync()?.to_vec())
}

/// i32 of a count the 32-bit BLAS and kernels take.
fn i32_of(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::unsupported(format!("{what} = {n} exceeds i32")))
}

/// The three-centre derivative's staging, formed once and read by every
/// contraction: the records, the cells, U and the Cartesian scratch.
struct ThreeCenter {
    n_atom: usize,
    n_c: usize,
    n_s: usize,
    naux_c: usize,
    naux_s: usize,
    n_aux_rec: usize,
    aux: DeviceBuf<f64>,
    /// Per class: (la, lb, n_rec, its 13-field records).
    classes: Vec<(i32, i32, usize, DeviceBuf<f64>)>,
    /// Every launch, `(class, lp, first cell, cells)`, and the cells.
    launches: Vec<(usize, i32, usize, usize)>,
    cells: DeviceBuf<i32>,
    u: DeviceBuf<f64>,
    u_aux: DeviceBuf<f64>,
    cart: DeviceBuf<f64>,
    /// The spherical Γ in its head (`naux_s n_s²`), which the aux index's
    /// gemm consumes; then the Cartesian transform's middle step
    /// (`naux_c n_c n_s`, never smaller).
    work: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
}

/// Each shell's atom.
fn shell_atoms(basis: &BasisSet) -> Vec<i32> {
    let mut atom_of = vec![0i32; basis.nshells() as usize];
    for a in 0..basis.natoms() {
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        atom_of[first..first + count].fill(a as i32);
    }
    atom_of
}

impl ThreeCenter {
    fn new(gpu: &GpuResources, budget: &Mem, x: &Inputs<'_>) -> Result<ThreeCenter> {
        let (basis, aux) = (x.basis, x.aux);
        let stream = gpu.stream();
        let d = x.dims;
        for s in basis.shells() {
            if s.angular_momentum() > 3 {
                return Err(Error::unsupported("geri3 covers orbital shells through f"));
            }
        }
        for s in aux.shells() {
            if s.angular_momentum() > 6 {
                return Err(Error::unsupported("geri3 covers aux shells through i"));
            }
        }

        // The shell table: exponents, coefficients, centres.
        let (n_shell, n_prim) = (d.n_shell, d.n_prim);
        let mut h_shells = vec![0.0; 2 * n_prim + 3 * n_shell];
        let mut prim = 0;
        for (s, shell) in basis.shells().iter().enumerate() {
            let c = shell.center();
            for p in shell.primitives() {
                h_shells[prim] = p.exponent;
                h_shells[n_prim + prim] = p.coefficient;
                prim += 1;
            }
            h_shells[2 * n_prim + s] = c.x;
            h_shells[2 * n_prim + n_shell + s] = c.y;
            h_shells[2 * n_prim + 2 * n_shell + s] = c.z;
        }
        let shells_dev = upload(budget, stream, &h_shells)?;

        // Each class's pairs, in for_each_pair's order.
        let mut pairs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); d.classes.len()];
        for_each_pair(basis, |la, lb, bra, ket| {
            let c = d
                .classes
                .iter()
                .position(|k| (k.la, k.lb) == (la, lb))
                .expect("every pair's class is counted");
            pairs[c].push((bra, ket));
        });
        let mut rank = vec![0i32; n_shell];
        let mut rank_of_l = [0i32; 8];
        for (s, shell) in basis.shells().iter().enumerate() {
            let l = shell.angular_momentum() as usize;
            rank[s] = rank_of_l[l];
            rank_of_l[l] += 1;
        }
        let atom_of = shell_atoms(basis);
        let aux_atom = shell_atoms(aux);

        // The aux records, and each aux shell's record range.
        let n_aux_rec = d.n_aux_prim;
        let mut h_aux = vec![0.0; AUX_FIELDS * n_aux_rec];
        let mut aux_rec = vec![0i32];
        let mut aux_of_l: Vec<Vec<usize>> = vec![Vec::new(); 7];
        let mut r = 0;
        for (s, shell) in aux.shells().iter().enumerate() {
            let c = shell.center();
            for p in shell.primitives() {
                let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
                for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                    h_aux[f * n_aux_rec + r] = v;
                }
                r += 1;
            }
            aux_rec.push(r as i32);
            aux_of_l[shell.angular_momentum() as usize].push(s);
        }
        let aux_dev = upload(budget, stream, &h_aux)?;

        // Each class's records on the device, and its cells on the host.
        let mut classes = Vec::with_capacity(d.classes.len());
        let mut launches = Vec::new();
        let mut cell_rows: Vec<[i32; CELL_FIELDS]> = Vec::new();
        for (c, class) in d.classes.iter().enumerate() {
            let n_pairs = pairs[c].len();
            let mut t = vec![0i32; 3 * n_shell + 3 * n_pairs + 2];
            let mut p = 0;
            for (s, shell) in basis.shells().iter().enumerate() {
                p += shell.nprimitives() as i32;
                t[s + 1] = p;
                t[n_shell + 1 + s] = basis.ao_offset_cart(s as u32) as i32;
                t[2 * n_shell + 1 + s] = rank[s];
            }
            let base = 3 * n_shell + 1;
            let mut rec_begin = vec![0i32];
            for (k, &(bra, ket)) in pairs[c].iter().enumerate() {
                let n = (basis.shells()[bra as usize].nprimitives()
                    * basis.shells()[ket as usize].nprimitives()) as i32;
                rec_begin.push(rec_begin[k] + n);
                t[base + k + 1] = rec_begin[k + 1];
                t[base + n_pairs + 1 + k] = bra as i32;
                t[base + 2 * n_pairs + 1 + k] = ket as i32;
            }
            let n_rec = class.n_rec;
            assert_eq!(rec_begin[n_pairs] as usize, n_rec, "the class's records");
            let mut h_t = pinned::<i32>(budget, t.len(), "the records' tables")?;
            h_t.copy_from_slice(&t);
            let mut t_dev = device::<i32>(budget, t.len(), "the records' tables")?;
            let mut f64s = device::<f64>(budget, RECORD_F64_FIELDS * n_rec, "the records")?;
            let mut i32s = device::<i32>(budget, RECORD_I32_FIELDS * n_rec, "the records")?;
            mmd_records(
                stream,
                (n_shell, n_prim),
                &shells_dev,
                (n_pairs, n_rec),
                h_t,
                &mut t_dev,
                &mut f64s,
                &mut i32s,
            )?
            .sync()?;
            for (lp, of_l) in aux_of_l.iter().enumerate() {
                if of_l.is_empty() {
                    continue;
                }
                let first = cell_rows.len();
                for (k, &(bra, ket)) in pairs[c].iter().enumerate() {
                    for &s in of_l {
                        cell_rows.push([
                            rec_begin[k],
                            rec_begin[k + 1],
                            aux_rec[s],
                            aux_rec[s + 1],
                            basis.ao_offset_cart(bra) as i32,
                            basis.ao_offset_cart(ket) as i32,
                            aux.ao_offset_cart(s as u32) as i32,
                            atom_of[bra as usize],
                            atom_of[ket as usize],
                            aux_atom[s],
                        ]);
                    }
                }
                launches.push((c, lp as i32, first, cell_rows.len() - first));
            }
            classes.push((class.la, class.lb, n_rec, f64s));
        }
        // Field-major within each launch's run of cells.
        let n_cell = cell_rows.len();
        let mut h_cells = vec![0i32; CELL_FIELDS * n_cell];
        for &(_, _, first, count) in &launches {
            for k in 0..count {
                for f in 0..CELL_FIELDS {
                    h_cells[CELL_FIELDS * first + f * count + k] = cell_rows[first + k][f];
                }
            }
        }
        let cells = upload(budget, stream, &h_cells)?;

        let (n_c, n_s) = (basis.nao_cart() as usize, basis.nao_sphe() as usize);
        let (naux_c, naux_s) = (aux.nao_cart() as usize, aux.nao_sphe() as usize);
        i32_of(naux_c * n_c * n_c, "the Cartesian Γ's naux nao²")?;
        let mut h_u = vec![0.0; n_c * n_s];
        spherical_transform_matrix(basis, &mut h_u);
        let mut h_u_aux = vec![0.0; naux_c * naux_s];
        spherical_transform_matrix(aux, &mut h_u_aux);
        Ok(ThreeCenter {
            n_atom: basis.natoms() as usize,
            n_c,
            n_s,
            naux_c,
            naux_s,
            n_aux_rec,
            aux: aux_dev,
            classes,
            launches,
            cells,
            u: upload(budget, stream, &h_u)?,
            u_aux: upload(budget, stream, &h_u_aux)?,
            cart: device::<f64>(budget, naux_c * n_c * n_c, "the Cartesian Γ")?,
            work: device::<f64>(budget, naux_c * n_c * n_s, "the Cartesian transform")?,
            g: device::<f64>(budget, 3 * basis.natoms() as usize, "G")?,
        })
    }

    /// Where the caller writes the spherical Γ, `P + naux (m + nao n)`,
    /// before [`Self::gradient`].
    fn gamma(&mut self) -> PartMut<'_, f64> {
        part_mut(&mut self.work, 0, self.naux_s * self.n_s * self.n_s)
    }

    /// `Σ_mnP Γ_mnP d(mn|P)/dR`, `n_atom × 3`, for the spherical Γ the
    /// caller wrote at [`Self::gamma`], which this consumes.
    fn gradient(&mut self, gpu: &mut GpuResources, budget: &Mem) -> Result<Vec<f64>> {
        let (n_c, n_s) = (self.n_c as i32, self.n_s as i32);
        let (qc, qs) = (self.naux_c as i32, self.naux_s as i32);
        // The aux index: cart = U_aux Γ, naux_c × n_s².
        let gamma = part(&self.work, 0, self.naux_s * self.n_s * self.n_s);
        gpu.gemm(
            OP_N,
            OP_N,
            qc,
            n_s * n_s,
            qs,
            1.0,
            &self.u_aux,
            qc,
            &gamma,
            qs,
            0.0,
            &mut self.cart,
            qc,
        )?;
        // The second AO index, per spherical first: (naux_c × n_s) Uᵀ.
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qc,
            n_c,
            n_s,
            1.0,
            &self.cart,
            qc,
            i64::from(qc) * i64::from(n_s),
            &self.u,
            n_c,
            0,
            0.0,
            &mut self.work,
            qc,
            i64::from(qc) * i64::from(n_c),
            n_s,
        )?;
        // The first: the (naux_c n_c) × n_s view times Uᵀ, into the
        // kernels' (m n_ao + n) n_aux + P.
        gpu.gemm(
            OP_N,
            OP_T,
            qc * n_c,
            n_c,
            n_s,
            1.0,
            &self.work,
            qc * n_c,
            &self.u,
            n_c,
            0.0,
            &mut self.cart,
            qc * n_c,
        )?;
        let stream = gpu.stream();
        stream.zero(&mut self.g)?;
        for &(c, lp, first, count) in &self.launches {
            let (la, lb, n_rec, ref bra) = self.classes[c];
            let cells = part(&self.cells, CELL_FIELDS * first, CELL_FIELDS * count);
            let g = self.g.as_mut_ptr();
            // SAFETY: every pointer is a live device buffer of the length
            // the kernel reads: the class's 13 × n_rec records, the aux's
            // 5 × n_aux_rec, the launch's 10 × count cells (each index in
            // them within the records, the AOs and the atoms, as written
            // above), the Cartesian Γ of naux_c n_c², and G of 3 n_atom; all
            // on this stream, which orders the launch after their writes.
            let status = unsafe {
                fb_rhf_gradient_three_center_class(
                    stream.raw(),
                    la,
                    lb,
                    lp,
                    n_rec as i32,
                    bra.as_ptr(),
                    self.n_aux_rec as i32,
                    self.aux.as_ptr(),
                    count as i32,
                    cells.as_ptr(),
                    n_c,
                    qc,
                    self.n_atom as i32,
                    self.cart.as_ptr(),
                    g,
                )
            };
            if status != 0 {
                return Err(Error::gpu(format!(
                    "geri3<{la}, {lb}, {lp}>: launch status {status}"
                )));
            }
        }
        download(budget, stream, &self.g)
    }
}

/// The device's share of the DF-RHF gradient (the module's list).
///
/// # Errors
/// A refused size, a failed copy, BLAS call or launch, or a metric that is
/// not positive definite.
pub fn two_electron(
    gpu: &mut GpuResources,
    budget: &Mem,
    x: &Inputs<'_>,
    split: bool,
) -> Result<TwoElectron> {
    let nao = x.basis.nao_sphe() as usize;
    let naux = x.dims.n_aux;
    let nocc = x.nocc;
    let (n, q, o) = (
        i32_of(nao, "nao")?,
        i32_of(naux, "naux")?,
        i32_of(nocc, "nocc")?,
    );
    let nn = i32_of(nao * nao, "nao²")?;
    i32_of(naux * nao * nao, "naux nao²")?;
    assert_eq!(x.b_packed.len(), naux * x.dims.n_col, "B is naux × n_col");
    assert!(
        nocc > 0 && nocc <= nao,
        "an occupied orbital, and no more than nao"
    );

    // Phase one, with B on the device: everything B is read for, then B
    // goes. Phase two, with the Cartesian Γ and its scratch: the two
    // three-centre contractions.
    let mut stages = Vec::new();
    let mut clock = std::time::Instant::now();
    let mut lap = |name: &'static str, stages: &mut Vec<_>| {
        stages.push((name, clock.elapsed()));
        clock = std::time::Instant::now();
    };
    let stream = gpu.stream();
    let b = upload_b(budget, stream, x)?;
    lap("unpack and upload B", &mut stages);
    let d = upload(budget, stream, x.d)?;
    let c = upload(budget, stream, x.c)?;
    let mut l = upload(budget, stream, x.metric)?;
    lap("upload D, C, (P|Q)", &mut stages);

    // L, in place over the metric's copy.
    let mut tile = device::<f64>(budget, CHOLESKY_TILE * CHOLESKY_TILE, "the Cholesky tile")?;
    let mut flag = device::<i32>(budget, 1, "the Cholesky flag")?;
    gpu.cholesky(naux, &mut l, &mut tile, &mut flag)?;
    let flag = download(budget, gpu.stream(), &flag)?;
    lap("Cholesky", &mut stages);
    if flag[0] != 0 {
        return Err(Error::numerical(format!(
            "the metric's leading minor {} is not positive",
            flag[0]
        )));
    }

    // Coulomb's fit: d = L⁻ᵀ (B vec D).
    let mut fitted = device::<f64>(budget, naux, "d")?;
    gpu.gemv(OP_N, q, nn, 1.0, &b, q, &d, 0.0, &mut fitted)?;
    gpu.trsm(
        LEFT,
        LOWER,
        OP_T,
        NON_UNIT,
        q,
        1,
        1.0,
        &l,
        q,
        &mut fitted,
        q,
    )?;

    // Exchange: X_(P m),j = Σ_n B_(P m),n C_nj, then c_P,ij = Σ_m X_(P m),j
    // C_mi per j, at P + naux (i + nocc j), solved by Lᵀ. B's last read.
    let occ = part(&c, 0, nao * nocc);
    let mut xw = device::<f64>(budget, naux * nao * nocc, "X and Y")?;
    gpu.gemm(
        OP_N,
        OP_N,
        q * n,
        o,
        n,
        1.0,
        &b,
        q * n,
        &occ,
        n,
        0.0,
        &mut xw,
        q * n,
    )?;
    // The free waits for the gemm (the runtime's free synchronizes).
    drop(b);
    let mut fit = device::<f64>(budget, naux * nocc * nocc, "the fitted occupied pairs")?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        q,
        o,
        n,
        1.0,
        &xw,
        q,
        i64::from(q) * i64::from(n),
        &occ,
        n,
        0,
        0.0,
        &mut fit,
        q,
        i64::from(q) * i64::from(o),
        o,
    )?;
    gpu.trsm(
        LEFT,
        LOWER,
        OP_T,
        NON_UNIT,
        q,
        o * o,
        1.0,
        &l,
        q,
        &mut fit,
        q,
    )?;
    // Y_(P i),n = Σ_j c_P,ij C_nj, at P + naux i + naux nocc n: xw's room.
    gpu.gemm(
        OP_N,
        OP_T,
        q * o,
        n,
        o,
        1.0,
        &fit,
        q * o,
        &occ,
        n,
        0.0,
        &mut xw,
        q * o,
    )?;
    let mut wk = device::<f64>(budget, naux * naux, "Wᴷ")?;
    gpu.gemm(
        OP_N,
        OP_T,
        q,
        q,
        o * o,
        1.0,
        &fit,
        q,
        &fit,
        q,
        0.0,
        &mut wk,
        q,
    )?;
    let w_exchange = download(budget, gpu.stream(), &wk)?;
    lap("fit: d, c, Y, Wᴷ", &mut stages);
    drop((wk, fit));
    let dv = download(budget, gpu.stream(), &fitted)?;
    let mut w_coulomb = vec![0.0; naux * naux];
    for qq in 0..naux {
        for p in 0..naux {
            w_coulomb[p + naux * qq] = -0.5 * dv[p] * dv[qq];
        }
    }

    // Phase two.
    let mut stage = ThreeCenter::new(gpu, budget, x)?;
    lap("stage records and cells", &mut stages);
    // Γᴷ: for each n, the naux × nao block -2 Σ_i Y_(P i),n C_mi at
    // P + naux (m + nao n) (Γᴷ is symmetric in m and n).
    let build_k = |gpu: &mut GpuResources, stage: &mut ThreeCenter| {
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            q,
            n,
            o,
            -2.0,
            &xw,
            q,
            i64::from(q) * i64::from(o),
            &occ,
            n,
            0,
            0.0,
            &mut stage.gamma(),
            q,
            i64::from(q) * i64::from(n),
            n,
        )
    };
    // Coulomb: Γᴶ = d ⊗ vec D, added to what Γ holds at `beta`.
    let build_j = |gpu: &mut GpuResources, stage: &mut ThreeCenter, beta: f64| {
        gpu.gemm(
            OP_N,
            OP_N,
            q,
            nn,
            1,
            1.0,
            &fitted,
            q,
            &d,
            1,
            beta,
            &mut stage.gamma(),
            q,
        )
    };
    let eri3 = if split {
        build_j(gpu, &mut stage, 0.0)?;
        let coulomb = stage.gradient(gpu, budget)?;
        lap("Γᴶ: Cartesian + geri3", &mut stages);
        build_k(gpu, &mut stage)?;
        let exchange = stage.gradient(gpu, budget)?;
        lap("Γᴷ: build, Cartesian + geri3", &mut stages);
        Eri3::Split { coulomb, exchange }
    } else {
        // The gradient is linear in Γ: one pass over Γᴶ + Γᴷ.
        build_k(gpu, &mut stage)?;
        build_j(gpu, &mut stage, 1.0)?;
        let both = stage.gradient(gpu, budget)?;
        lap("Γᴶ + Γᴷ: build, Cartesian + geri3", &mut stages);
        Eri3::Fused(both)
    };
    Ok(TwoElectron {
        stages,
        eri3,
        w_coulomb,
        w_exchange,
    })
}
