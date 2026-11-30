//! The device half of the gradient: everything that reads the fit, on one
//! GPU. `cpp-final:src/gradient/df_rhf.cpp`'s two-electron part, step for step:
//!
//! B and Γ go through the card an aux batch at a time, a run of whole aux
//! shells (the J/K pass's shape, `fb-integrals`' `build_jk`): what is held
//! whole on the device is L, Wᴷ, d and the orbitals, and on the host the
//! fitted occupied pairs `naux × nocc²`.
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
//! - **(mn|P)'s derivative.** The spherical Γ as it is built, read by
//!   FelizJueves's `ssgeri3<la, lb, lP>`, one launch per class, each thread
//!   carrying its cell's Γ block to the Cartesian functions in registers
//!   and adding atomically into one `n_atom × 3` G. The bra records are
//!   `fb-integrals-sys`'s `mmd_records`, formed on the device from the
//!   shell table; the cells are written on the host.
//!
//! `Wᴶ` and `Wᴷ` come back to the host, whose `(P|Q)` derivative contracts
//! them ([`crate::host::metric_gradient`]).

use std::ffi::c_void;
use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{
    CHOLESKY_TILE, DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, Stream, part, part_mut,
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_integrals_sys::{
    RECORD_F64_FIELDS, RECORD_I32_FIELDS, gather_tables, mmd_records, packed_gather,
};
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
    /// The aux batches B and Γ went through.
    pub batches: usize,
}

/// The three-centre half, `n_atom × 3`.
pub enum Eri3 {
    /// Coulomb's and exchange's apart, `Σ Γᴶ d(mn|P)/dR` and
    /// `Σ Γᴷ d(mn|P)/dR`: two `ssgeri3` passes.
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
    /// At most this many aux functions per batch, when given; otherwise as
    /// many as the card holds.
    pub aux_rows: Option<usize>,
    /// Two rooms of each buffer the copy ring writes, one per batch
    /// parity, so batch k + 1's copies run on the GPU beside batch k's
    /// compute; otherwise one room, and a batch's copies wait for the
    /// compute before them. Off by default: the second room halves the
    /// batch width, which costs more than the overlap gains (README,
    /// "Measured").
    pub two_rooms: bool,
}

/// The gather's tables over B's pair columns, as `fb-integrals`' J/K pass
/// writes them (its `pair_columns`): each column's row `m`, then its column
/// `n`; and its weight, 1 on a diagonal shell pair's column (whose
/// upper-triangle twin the gather skips) and 2 on any other. Classes in
/// order, each class's pairs in `for_each_pair`'s order, each pair's
/// `(a, b)` a-major.
fn pair_tables(x: &Inputs<'_>) -> (Vec<i32>, Vec<f64>) {
    let n_col = x.dims.n_col;
    let mut first_col = Vec::with_capacity(x.dims.classes.len());
    let mut at = 0;
    for c in &x.dims.classes {
        first_col.push(at);
        at += c.n_pair * c.sph();
    }
    assert_eq!(at, n_col, "the classes' columns are B's");
    let mut filled = vec![0usize; x.dims.classes.len()];
    let mut tables = vec![0i32; 2 * n_col];
    let mut weights = vec![0.0; n_col];
    for_each_pair(x.basis, |la, lb, bra, ket| {
        let c = x
            .dims
            .classes
            .iter()
            .position(|k| (k.la, k.lb) == (la, lb))
            .expect("every pair's class is counted");
        let oa = x.basis.ao_offset_sphe(bra) as i32;
        let ob = x.basis.ao_offset_sphe(ket) as i32;
        let mut col = first_col[c] + filled[c] * x.dims.classes[c].sph();
        for ia in 0..2 * la + 1 {
            for ib in 0..2 * lb + 1 {
                tables[col] = oa + ia;
                tables[n_col + col] = ob + ib;
                weights[col] = if bra == ket { 1.0 } else { 2.0 };
                col += 1;
            }
        }
        filled[c] += 1;
    });
    (tables, weights)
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
    /// The device memory free now, less the budget's margin, bytes.
    fn free(&self) -> Result<u64> {
        let caps = Caps::read(&[self.physical], &[None], None, Backing::Real)?;
        Ok(caps.device[0].used)
    }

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

/// One `ssgeri3` launch over a batch's cells: `(class, lp, first cell,
/// cells)`.
type Launch = (usize, i32, usize, usize);

/// One pinned slot of the copy ring, at most, in elements (128 MiB of
/// doubles).
const SLOT: usize = 1 << 24;

/// A waiter on a copy in flight: it blocks until the copy has run and
/// hands its host end back.
type Waiter<'s, H> = Box<dyn FnOnce() -> Result<H> + 's>;

/// The copy ring's two slots of host ends `H`: each either home, free for
/// the host to fill, or away with a copy in flight on its fork stream.
/// The host fills one slot while the other's copy, and the compute it
/// joins, runs.
struct Slots<'s, H> {
    home: [Option<H>; 2],
    away: [Option<Waiter<'s, H>>; 2],
}

impl<'s, H> Slots<'s, H> {
    fn new(a: H, b: H) -> Slots<'s, H> {
        Slots {
            home: [Some(a), Some(b)],
            away: [None, None],
        }
    }

    /// Slot `s`'s host end, once its copy in flight has run.
    fn take(&mut self, s: usize) -> Result<H> {
        if let Some(wait) = self.away[s].take() {
            self.home[s] = Some(wait()?);
        }
        Ok(self.home[s]
            .take()
            .expect("a slot's host end is home or away"))
    }

    /// Slot `s` away, on a copy in flight.
    fn send(&mut self, s: usize, wait: Waiter<'s, H>) {
        self.away[s] = Some(wait);
    }

    /// Slot `s` home again, unused.
    fn put(&mut self, s: usize, h: H) {
        self.home[s] = Some(h);
    }
}

/// What ring stream `f` holds from now on runs after what `compute` holds
/// now: called right after the last compute that reads the device room
/// `f`'s next copies write, so those copies run beside the compute
/// enqueued after it.
fn release(f: &ForkStream, compute: &Stream) -> Status {
    f.fork_from(compute)
}

/// What `compute` holds from now on runs after what ring stream `f` holds
/// now: called after `f`'s copies, before the compute that reads them.
fn acquire(f: &ForkStream, compute: &Stream) -> Status {
    f.record_join()?;
    f.join_into(compute)
}

/// One aux batch: a run of whole aux shells, so each of its cells' aux
/// functions is in it.
struct Batch {
    /// Its aux functions: rows of B and of Γ.
    funcs: Range<usize>,
    /// Its aux shells.
    shells: Range<usize>,
}

/// The aux shells in runs of at most `width` functions each, a shell wider
/// than `width` on its own.
fn aux_batches(aux: &BasisSet, width: usize) -> Vec<Batch> {
    let n_shell = aux.nshells() as usize;
    let naux = aux.nao_sphe() as usize;
    let off = |s: usize| {
        if s == n_shell {
            naux
        } else {
            aux.ao_offset_sphe(s as u32) as usize
        }
    };
    let mut out = Vec::new();
    let mut first = 0;
    while first < n_shell {
        let mut last = first + 1;
        while last < n_shell && off(last + 1) - off(first) <= width {
            last += 1;
        }
        out.push(Batch {
            funcs: off(first)..off(last),
            shells: first..last,
        });
        first = last;
    }
    out
}

/// The three-centre derivative's staging: the records, formed once, and
/// one aux batch's cells at a time, with G (or Coulomb's and exchange's
/// apart) accumulated across the batches.
struct ThreeCenter {
    n_atom: usize,
    nao: usize,
    n_aux_rec: usize,
    aux: DeviceBuf<f64>,
    /// Per class: (la, lb, n_rec, its 13-field records).
    classes: Vec<(i32, i32, usize, DeviceBuf<f64>)>,
    /// Per class, its pairs: (record range, off_a, off_b, atom_a, atom_b).
    pairs: Vec<Vec<[i32; 6]>>,
    /// Per aux shell: (record range, offset, atom, l).
    aux_shells: Vec<[i32; 5]>,
    /// One batch's cells, the widest batch's room: one room per buffer
    /// parity, so the next batch's cells go up while this one's run.
    cells: [DeviceBuf<i32>; 2],
    /// One accumulator per contraction: one fused, two split.
    g: Vec<DeviceBuf<f64>>,
}

impl ThreeCenter {
    /// The records on the device and the cells' tables on the host, with
    /// `n_g` accumulators and room for `max_cells` cells in each of
    /// `rooms` (one or two) rooms.
    fn new(
        gpu: &GpuResources,
        budget: &Mem,
        x: &Inputs<'_>,
        n_g: usize,
        max_cells: usize,
        rooms: usize,
    ) -> Result<ThreeCenter> {
        let (basis, aux) = (x.basis, x.aux);
        let stream = gpu.stream();
        let d = x.dims;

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
        let mut class_pairs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); d.classes.len()];
        for_each_pair(basis, |la, lb, bra, ket| {
            let c = d
                .classes
                .iter()
                .position(|k| (k.la, k.lb) == (la, lb))
                .expect("every pair's class is counted");
            class_pairs[c].push((bra, ket));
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
        let mut aux_shells = Vec::with_capacity(aux.nshells() as usize);
        let mut r = 0;
        for (s, shell) in aux.shells().iter().enumerate() {
            let c = shell.center();
            let first = r as i32;
            for p in shell.primitives() {
                let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
                for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                    h_aux[f * n_aux_rec + r] = v;
                }
                r += 1;
            }
            aux_shells.push([
                first,
                r as i32,
                aux.ao_offset_sphe(s as u32) as i32,
                aux_atom[s],
                shell.angular_momentum(),
            ]);
        }
        let aux_dev = upload(budget, stream, &h_aux)?;

        // Each class's records on the device, and its pairs' cell fields.
        let mut classes = Vec::with_capacity(d.classes.len());
        let mut pairs = Vec::with_capacity(d.classes.len());
        for (c, class) in d.classes.iter().enumerate() {
            let n_pairs = class_pairs[c].len();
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
            let mut fields = Vec::with_capacity(n_pairs);
            for (k, &(bra, ket)) in class_pairs[c].iter().enumerate() {
                let n = (basis.shells()[bra as usize].nprimitives()
                    * basis.shells()[ket as usize].nprimitives()) as i32;
                rec_begin.push(rec_begin[k] + n);
                t[base + k + 1] = rec_begin[k + 1];
                t[base + n_pairs + 1 + k] = bra as i32;
                t[base + 2 * n_pairs + 1 + k] = ket as i32;
                fields.push([
                    rec_begin[k],
                    rec_begin[k + 1],
                    basis.ao_offset_sphe(bra) as i32,
                    basis.ao_offset_sphe(ket) as i32,
                    atom_of[bra as usize],
                    atom_of[ket as usize],
                ]);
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
            classes.push((class.la, class.lb, n_rec, f64s));
            pairs.push(fields);
        }

        let mut g = Vec::with_capacity(n_g);
        for _ in 0..n_g {
            let mut gi = device::<f64>(budget, 3 * basis.natoms() as usize, "G")?;
            stream.zero(&mut gi)?;
            g.push(gi);
        }
        Ok(ThreeCenter {
            n_atom: basis.natoms() as usize,
            nao: basis.nao_sphe() as usize,
            n_aux_rec,
            aux: aux_dev,
            classes,
            pairs,
            aux_shells,
            cells: [
                device::<i32>(budget, CELL_FIELDS * max_cells.max(1), "a batch's cells")?,
                device::<i32>(
                    budget,
                    if rooms > 1 {
                        CELL_FIELDS * max_cells.max(1)
                    } else {
                        0
                    },
                    "a batch's cells",
                )?,
            ],
            g,
        })
    }

    /// The cells of `batch`, every pair against each of its aux shells.
    fn cells_of(n_pairs_total: usize, batch: &Batch) -> usize {
        n_pairs_total * batch.shells.len()
    }

    /// Write `batch`'s cells, field-major within each (class, lp) launch,
    /// into `host`, and return the launches, `(class, lp, first cell,
    /// cells)`.
    fn write_cells(&self, host: &mut Vec<i32>, batch: &Batch) -> Vec<Launch> {
        let p0 = batch.funcs.start as i32;
        let mut of_l: Vec<Vec<usize>> = vec![Vec::new(); 7];
        for s in batch.shells.clone() {
            of_l[self.aux_shells[s][4] as usize].push(s);
        }
        let mut launches = Vec::new();
        let mut at = 0;
        for (c, pairs) in self.pairs.iter().enumerate() {
            for (lp, shells) in of_l.iter().enumerate() {
                if shells.is_empty() || pairs.is_empty() {
                    continue;
                }
                let count = pairs.len() * shells.len();
                launches.push((c, lp as i32, at, count));
                at += count;
            }
        }
        host.clear();
        host.resize(CELL_FIELDS * at, 0);
        let mut rest: &mut [i32] = host;
        for &(c, lp, _, count) in &launches {
            let (run, after) = rest.split_at_mut(CELL_FIELDS * count);
            rest = after;
            let pairs = &self.pairs[c];
            let shells = &of_l[lp as usize];
            let ns = shells.len();
            let aux_shells = &self.aux_shells;
            run.par_chunks_mut(count)
                .enumerate()
                .for_each(|(f, field)| {
                    field
                        .par_chunks_mut(ns)
                        .zip(pairs.par_iter())
                        .for_each(|(out, pr)| {
                            for (v, &s) in out.iter_mut().zip(shells) {
                                let a = &aux_shells[s];
                                *v = match f {
                                    0 => pr[0],
                                    1 => pr[1],
                                    2 => a[0],
                                    3 => a[1],
                                    4 => pr[2],
                                    5 => pr[3],
                                    6 => a[2] - p0,
                                    7 => pr[4],
                                    8 => pr[5],
                                    _ => a[3],
                                };
                            }
                        });
                });
        }
        launches
    }

    /// Add `Σ Γ d(mn|P)/dR` over `batch`'s cells, in room `room`, into
    /// accumulator `which`, for the spherical Γ of the batch, `rows nao²`
    /// at `(P - p0) + rows (m + nao n)`.
    fn add(
        &mut self,
        gpu: &mut GpuResources,
        (launches, room): (&[Launch], usize),
        rows: usize,
        gamma: &impl DeviceSlice<f64>,
        which: usize,
    ) -> Result<()> {
        assert!(
            gamma.len() >= rows * self.nao * self.nao,
            "the batch's Γ is rows nao²"
        );
        let stream = gpu.stream();
        for &(c, lp, first, count) in launches {
            let (la, lb, n_rec, ref bra) = self.classes[c];
            let cells = part(&self.cells[room], CELL_FIELDS * first, CELL_FIELDS * count);
            let g = self.g[which].as_mut_ptr();
            // SAFETY: every pointer is a live device buffer of the length
            // the kernel reads: the class's 13 × n_rec records, the aux's
            // 5 × n_aux_rec, the launch's 10 × count cells (each index in
            // them within the records, the spherical AOs, the batch's rows
            // and the atoms, as written by `write_cells`), the batch's
            // spherical Γ of rows nao² (asserted above), and G of
            // 3 n_atom; all on this stream, which orders the launch after
            // their writes.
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
                    self.nao as i32,
                    rows as i32,
                    self.n_atom as i32,
                    gamma.as_ptr(),
                    g,
                )
            };
            if status != 0 {
                return Err(Error::gpu(format!(
                    "ssgeri3<{la}, {lb}, {lp}>: launch status {status}"
                )));
            }
        }
        Ok(())
    }

    /// Each accumulator, `n_atom × 3`.
    fn finish(&self, gpu: &GpuResources, budget: &Mem) -> Result<Vec<Vec<f64>>> {
        self.g
            .iter()
            .map(|g| download(budget, gpu.stream(), g))
            .collect()
    }
}

/// The per-batch device buffers: B's squares (then Γ, then a column chunk
/// of the fitted occupied pairs) and the batch's occupied pairs (then its
/// rows of c), one room per buffer parity when there is more than one
/// batch, since the ring writes them; and X (then Y), which only the
/// compute stream touches.
struct BatchBufs {
    sq: [DeviceBuf<f64>; 2],
    xy: DeviceBuf<f64>,
    ab: [DeviceBuf<f64>; 2],
}

/// The device's share of the DF-RHF gradient (the module's list), B and Γ
/// an aux batch at a time: `aux_rows`, when given, caps a batch's rows
/// (the tests' many-batch case); otherwise the batch is as wide as what is
/// free on the card holds.
///
/// # Errors
/// A refused size, a failed copy, BLAS call or launch, or a metric that is
/// not positive definite.
#[allow(clippy::too_many_lines, reason = "the device half, step for step")]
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
    let n2 = nao * nao;
    let o2 = nocc * nocc;
    let nn = i32_of(n2, "nao²")?;
    assert_eq!(x.b_packed.len(), naux * x.dims.n_col, "B is naux × n_col");
    assert!(
        nocc > 0 && nocc <= nao,
        "an occupied orbital, and no more than nao"
    );
    for s in x.basis.shells() {
        if s.angular_momentum() > 3 {
            return Err(Error::unsupported(
                "ssgeri3 covers orbital shells through f",
            ));
        }
    }
    for s in x.aux.shells() {
        if s.angular_momentum() > 6 {
            return Err(Error::unsupported("ssgeri3 covers aux shells through i"));
        }
    }

    let mut stages = Vec::new();
    let mut clock = std::time::Instant::now();
    let mut lap = |name: &'static str, stages: &mut Vec<_>| {
        stages.push((name, clock.elapsed()));
        clock = std::time::Instant::now();
    };
    let d = upload(budget, gpu.stream(), x.d)?;
    let c = upload(budget, gpu.stream(), x.c)?;
    let mut l = upload(budget, gpu.stream(), x.metric)?;
    lap("upload D, C, (P|Q)", &mut stages);

    // L, in place over the metric's copy.
    {
        let mut tile = device::<f64>(budget, CHOLESKY_TILE * CHOLESKY_TILE, "the Cholesky tile")?;
        let mut flag = device::<i32>(budget, 1, "the Cholesky flag")?;
        gpu.cholesky(naux, &mut l, &mut tile, &mut flag)?;
        let flag = download(budget, gpu.stream(), &flag)?;
        if flag[0] != 0 {
            return Err(Error::numerical(format!(
                "the metric's leading minor {} is not positive",
                flag[0]
            )));
        }
    }
    lap("Cholesky", &mut stages);

    let occ = part(&c, 0, nao * nocc);
    let mut fitted = device::<f64>(budget, naux, "d")?;
    let mut wk = device::<f64>(budget, naux * naux, "Wᴷ")?;
    let n_g = if split { 2 } else { 1 };
    let n_pairs_total = x.dims.n_shell_pair;
    let max_shell = x
        .aux
        .shells()
        .iter()
        .map(|s| 2 * s.angular_momentum() as usize + 1)
        .max()
        .unwrap_or(1);

    // The batch width: what is free on the card now, less the records,
    // and the gather's room, over what one row of a batch takes; capped by
    // the 32-bit index of rows nao² and by one pinned slot of the batch's
    // occupied pairs.
    let records: usize = x
        .dims
        .classes
        .iter()
        .map(|k| 8 * RECORD_F64_FIELDS * k.n_rec + 4 * RECORD_I32_FIELDS * k.n_rec)
        .sum();
    let n_col = x.dims.n_col;
    // The gather's packed rows: a slot's worth on the device, and its
    // tables and weights.
    let rows_per_chunk = (SLOT / n_col).max(1);
    let gather_bytes = 2 * (8 * rows_per_chunk * n_col + 4 * 2 * n_col) + 8 * n_col;
    let free = usize::try_from(budget.free()?)
        .unwrap_or(usize::MAX)
        .saturating_sub(gather_bytes);
    let shells_per_row = x.aux.nshells() as f64 / naux as f64;
    let cell_row =
        (4.0 * CELL_FIELDS as f64 * n_pairs_total as f64 * shells_per_row * 1.25).ceil() as usize;
    // One room of each buffer; with `two_rooms` and more than one batch,
    // two rooms of the ring's buffers, so batch k + 1's copies run beside
    // batch k's compute.
    let one_room = 8 * (n2 + nao * nocc + o2) + cell_row;
    let two_rooms = 8 * (2 * n2 + nao * nocc + 2 * o2) + 2 * cell_row;
    let room = free.saturating_sub(2 * records);
    let caps = |w: usize| {
        let mut w = w
            .min(naux)
            .min(i32::MAX as usize / n2)
            .min(SLOT / o2.max(1))
            .max(max_shell);
        if let Some(cap) = x.aux_rows {
            w = w.min(cap.max(max_shell));
        }
        w
    };
    let mut width = caps(room / one_room);
    if width < naux && x.two_rooms {
        width = caps(room / two_rooms);
    }
    // The buffers at that width, halving it while they do not fit.
    let (batches, bufs, mut tc) = loop {
        let batches = aux_batches(x.aux, width);
        let rows = batches.iter().map(|b| b.funcs.len()).max().unwrap_or(1);
        let max_cells = batches
            .iter()
            .map(|b| ThreeCenter::cells_of(n_pairs_total, b))
            .max()
            .unwrap_or(1);
        let second = usize::from(x.two_rooms && batches.len() > 1);
        let made = (|| -> Result<(BatchBufs, ThreeCenter)> {
            let tc = ThreeCenter::new(gpu, budget, x, n_g, max_cells, 1 + second)?;
            let bufs = BatchBufs {
                sq: [
                    device::<f64>(budget, rows * n2, "a batch of B's squares")?,
                    device::<f64>(budget, second * rows * n2, "a batch of B's squares")?,
                ],
                xy: device::<f64>(budget, rows * nao * nocc, "a batch's X")?,
                ab: [
                    device::<f64>(budget, rows * o2, "a batch's occupied pairs")?,
                    device::<f64>(budget, second * rows * o2, "a batch's occupied pairs")?,
                ],
            };
            Ok((bufs, tc))
        })();
        match made {
            Ok((bufs, tc)) => break (batches, bufs, tc),
            Err(e) if width > max_shell && e.to_string().contains("past the card") => {
                width = (width / 2).max(max_shell);
            }
            Err(e) => return Err(e),
        }
    };
    let BatchBufs {
        mut sq,
        mut xy,
        mut ab,
    } = bufs;
    // The copy ring: two fork streams, one per buffer parity. Stream b is
    // released (forked from the compute stream) right after the compute
    // that last reads room b, and acquired (joined into it) right before
    // the compute that reads what its copies wrote: so batch k + 1's copies
    // run beside batch k's compute. Batch k's parity is k mod 2 with two
    // rooms; with one, every batch is parity 0, and its copies wait for
    // the batch before's compute. Pass one's downloads of A go on a stream
    // of their own, released after each batch's compute and acquired
    // before the next's, so they run beside the uploads. The host fills
    // one pinned slot while the GPU runs what was enqueued before.
    let two = x.two_rooms && batches.len() > 1;
    let parity = |k: usize| if two { k % 2 } else { 0 };
    let ring = [
        ForkStream::new(budget.physical),
        ForkStream::new(budget.physical),
    ];
    let down = ForkStream::new(budget.physical);
    let (h_tables, h_weights) = pair_tables(x);
    let weights = upload(budget, gpu.stream(), &h_weights)?;
    // Each room's gather tables, checked and uploaded once on its ring
    // stream, which every gather into the room launches on.
    let mut gathers = Vec::new();
    for f in &ring {
        let dev = device::<i32>(budget, 2 * n_col, "the gather's tables")?;
        let mut t = pinned::<i32>(budget, 2 * n_col, "the gather's tables")?;
        t.copy_from_slice(&h_tables);
        let (g, up) = gather_tables(f.stream(), (nao, n_col), t, dev)?;
        drop(up.sync()?);
        gathers.push(g);
    }
    let mut packed_dev = [
        device::<f64>(budget, rows_per_chunk * n_col, "a chunk of B's packed rows")?,
        device::<f64>(budget, rows_per_chunk * n_col, "a chunk of B's packed rows")?,
    ];
    let rows_max = batches.iter().map(|b| b.funcs.len()).max().unwrap_or(1);
    let slot_len = (rows_per_chunk.min(rows_max) * n_col).max(rows_max * o2);
    let slot = || -> Result<(PinnedBuf<f64>, PinnedBuf<i32>)> {
        let f = pinned::<f64>(budget, slot_len, "a ring slot")?;
        let mut t = pinned::<i32>(budget, 2 * n_col, "the gather's tables")?;
        t.copy_from_slice(&h_tables);
        Ok((f, t))
    };
    let mut slots = Slots::new(slot()?, slot()?);
    let a_len = rows_max * o2;
    let mut a_slots = Slots::new(
        pinned::<f64>(budget, a_len, "a batch's occupied pairs")?,
        pinned::<f64>(budget, a_len, "a batch's occupied pairs")?,
    );
    let mut a_meta: [Option<(usize, usize)>; 2] = [None, None];
    let mut cell_slots = Slots::new(
        pinned::<i32>(budget, SLOT, "a ring slot of cells")?,
        pinned::<i32>(budget, SLOT, "a ring slot of cells")?,
    );
    lap("stage records, size the batches", &mut stages);

    // Phase one, a batch of B's rows at a time: each chunk of its packed
    // rows copied into a slot, uploaded and gathered into the squares on
    // the ring; then u = B vec D into d's slice, and the batch's occupied
    // pairs A_Q,ij = (C_occᵀ B_Q C_occ)_ij, downloaded on the ring and
    // scattered into the host's naux × nocc² at P + naux (i + nocc j)
    // while the next batch runs.
    let mut hc = vec![0.0f64; naux * o2];
    let scatter = |hc: &mut [f64], a: &[f64], p0: usize, rows: usize| {
        hc.par_chunks_mut(naux).enumerate().for_each(|(col, hcol)| {
            hcol[p0..p0 + rows].copy_from_slice(&a[rows * col..][..rows]);
        });
    };
    let mut turn = 0usize;
    for f in &ring {
        release(f, gpu.stream())?;
    }
    for (k, batch) in batches.iter().enumerate() {
        let (p0, rows) = (batch.funcs.start, batch.funcs.len());
        let r = rows as i32;
        let b = parity(k);
        let st = ring[b].stream();
        // B's squares in room b, Q-slowest: B_Q at (Q - p0) nao²,
        // (m + nao n).
        for q0 in (p0..p0 + rows).step_by(rows_per_chunk) {
            let count = rows_per_chunk.min(p0 + rows - q0);
            let s = turn % 2;
            turn += 1;
            let (mut packed, tables) = slots.take(s)?;
            packed[..count * n_col].copy_from_slice(&x.b_packed[q0 * n_col..][..count * n_col]);
            let mut dst = part_mut(&mut packed_dev[b], 0, count * n_col);
            let up = st.upload(&mut dst, packed)?;
            let mut slab = part_mut(&mut sq[b], (q0 - p0) * n2, count * n2);
            packed_gather(
                &gathers[b],
                count,
                &weights,
                &part(&packed_dev[b], 0, count * n_col),
                &mut slab,
            )?;
            slots.send(s, Box::new(move || Ok((up.sync()?, tables))));
        }
        acquire(&ring[b], gpu.stream())?;
        // The A gemm below rewrites a room a download may still read.
        acquire(&down, gpu.stream())?;
        let squares = part(&sq[b], 0, rows * n2);
        gpu.gemv(
            OP_T,
            nn,
            r,
            1.0,
            &squares,
            nn,
            &d,
            0.0,
            &mut part_mut(&mut fitted, p0, rows),
        )?;
        // X_Q = B_Q C_occ, n × nocc per Q.
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            n,
            o,
            n,
            1.0,
            &squares,
            n,
            i64::from(nn),
            &occ,
            n,
            0,
            0.0,
            &mut xy,
            n,
            i64::from(n) * i64::from(o),
            r,
        )?;
        // A_(Q i),j = Σ_m X_Q(m, j) C_mi, per j, at Q + rows (i + nocc j).
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            r,
            o,
            n,
            1.0,
            &xy,
            n * o,
            i64::from(n),
            &occ,
            n,
            0,
            0.0,
            &mut ab[b],
            r,
            i64::from(r) * i64::from(o),
            o,
        )?;
        // Room b is read for the last time by this batch's compute: ring b
        // released behind it. This batch's A down on the download stream,
        // so it runs beside the next batch's uploads; the one before it
        // scattered on the host meanwhile.
        release(&ring[b], gpu.stream())?;
        release(&down, gpu.stream())?;
        let s = k % 2;
        let a_host = a_slots.take(s)?;
        let wait = down
            .stream()
            .download(a_host, &part(&ab[b], 0, rows * o2))?;
        a_slots.send(s, Box::new(move || wait.sync()));
        a_meta[s] = Some((p0, rows));
        if let Some((pp, pr)) = a_meta[1 - s].take() {
            let a = a_slots.take(1 - s)?;
            scatter(&mut hc, &a, pp, pr);
            a_slots.put(1 - s, a);
        }
    }
    for (s, meta) in a_meta.iter_mut().enumerate() {
        if let Some((pp, pr)) = meta.take() {
            let a = a_slots.take(s)?;
            scatter(&mut hc, &a, pp, pr);
            a_slots.put(s, a);
        }
    }
    for f in ring.iter().chain([&down]) {
        acquire(f, gpu.stream())?;
    }
    lap("pass one: B, u, the occupied pairs", &mut stages);

    // d = L⁻ᵀ u.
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
    // c = L⁻ᵀ A, a chunk of (i, j) columns at a time, each independent;
    // Wᴷ = c cᵀ summed over the chunks. Through one slot, each copy
    // waited for.
    let (mut stage, tables0) = slots.take(0)?;
    assert!(stage.len() >= naux, "a slot holds a column of c");
    let cols = (sq[0].len() / naux).min(stage.len() / naux).min(o2).max(1);
    for (k, c0) in (0..o2).step_by(cols).enumerate() {
        let count = cols.min(o2 - c0);
        let k_i = count as i32;
        let host = &mut hc[naux * c0..naux * (c0 + count)];
        let mut chunk = part_mut(&mut sq[0], 0, naux * count);
        stage[..naux * count].copy_from_slice(host);
        stage = gpu.stream().upload(&mut chunk, stage)?.sync()?;
        gpu.trsm(
            LEFT, LOWER, OP_T, NON_UNIT, q, k_i, 1.0, &l, q, &mut chunk, q,
        )?;
        let chunk = part(&sq[0], 0, naux * count);
        gpu.gemm(
            OP_N,
            OP_T,
            q,
            q,
            k_i,
            1.0,
            &chunk,
            q,
            &chunk,
            q,
            if k == 0 { 0.0 } else { 1.0 },
            &mut wk,
            q,
        )?;
        stage = gpu.stream().download(stage, &chunk)?.sync()?;
        host.copy_from_slice(&stage[..naux * count]);
    }
    slots.put(0, (stage, tables0));
    let w_exchange = download(budget, gpu.stream(), &wk)?;
    drop((wk, l));
    let dv = download(budget, gpu.stream(), &fitted)?;
    let mut w_coulomb = vec![0.0; naux * naux];
    for qq in 0..naux {
        for p in 0..naux {
            w_coulomb[p + naux * qq] = -0.5 * dv[p] * dv[qq];
        }
    }
    lap("fit: d, c, Wᴶ, Wᴷ", &mut stages);

    // Phase two, a batch of Γ's rows at a time: the batch's c and cells
    // written on the host and uploaded on the ring while the batch before
    // runs, then its Γᴷ and Γᴶ built and ssgeri3 over its cells.
    let mut cells_host = Vec::new();
    let mut cell_turn = 0usize;
    for f in &ring {
        release(f, gpu.stream())?;
    }
    for (k, batch) in batches.iter().enumerate() {
        let (p0, rows) = (batch.funcs.start, batch.funcs.len());
        let r = rows as i32;
        let b = parity(k);
        let st = ring[b].stream();
        // The batch's c in room b, at Q + rows (i + nocc j).
        let s = turn % 2;
        turn += 1;
        let (mut c_host, tables) = slots.take(s)?;
        c_host[..rows * o2]
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(col, out)| out.copy_from_slice(&hc[naux * col + p0..][..rows]));
        let wait = st.upload(&mut part_mut(&mut ab[b], 0, rows * o2), c_host)?;
        slots.send(s, Box::new(move || Ok((wait.sync()?, tables))));
        // Its cells, a slot at a time.
        let launches = tc.write_cells(&mut cells_host, batch);
        for f0 in (0..cells_host.len()).step_by(SLOT) {
            let count = SLOT.min(cells_host.len() - f0);
            let s = cell_turn % 2;
            cell_turn += 1;
            let mut c_cells = cell_slots.take(s)?;
            c_cells[..count].copy_from_slice(&cells_host[f0..f0 + count]);
            let wait = st.upload(&mut part_mut(&mut tc.cells[b], f0, count), c_cells)?;
            cell_slots.send(s, Box::new(move || wait.sync()));
        }
        acquire(&ring[b], gpu.stream())?;
        let d_rows = part(&fitted, p0, rows);
        // Y_(Q i),n = Σ_j c_Q,ij C_nj, at Q + rows i + rows nocc n.
        let build_k = |gpu: &mut GpuResources, sq: &mut DeviceBuf<f64>, xy: &mut DeviceBuf<f64>| {
            gpu.gemm(
                OP_N,
                OP_T,
                r * o,
                n,
                o,
                1.0,
                &part(&ab[b], 0, rows * o2),
                r * o,
                &occ,
                n,
                0.0,
                xy,
                r * o,
            )?;
            // Γᴷ: for each n, the rows × nao block -2 Σ_i Y_(Q i),n C_mi at
            // Q + rows (m + nao n).
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                r,
                n,
                o,
                -2.0,
                xy,
                r,
                i64::from(r) * i64::from(o),
                &occ,
                n,
                0,
                0.0,
                &mut part_mut(sq, 0, rows * n2),
                r,
                i64::from(r) * i64::from(n),
                n,
            )
        };
        // Γᴶ = d ⊗ vec D over the batch's rows, added at `beta`.
        let build_j = |gpu: &mut GpuResources, sq: &mut DeviceBuf<f64>, beta: f64| {
            gpu.gemm(
                OP_N,
                OP_N,
                r,
                nn,
                1,
                1.0,
                &d_rows,
                r,
                &d,
                1,
                beta,
                &mut part_mut(sq, 0, rows * n2),
                r,
            )
        };
        // Γ in room 0: only the compute stream touches it in this pass.
        let gamma = &mut sq[0];
        if split {
            build_j(gpu, gamma, 0.0)?;
            tc.add(gpu, (&launches, b), rows, &part(gamma, 0, rows * n2), 0)?;
            build_k(gpu, gamma, &mut xy)?;
            tc.add(gpu, (&launches, b), rows, &part(gamma, 0, rows * n2), 1)?;
        } else {
            // The gradient is linear in Γ: one pass over Γᴶ + Γᴷ.
            build_k(gpu, gamma, &mut xy)?;
            build_j(gpu, gamma, 1.0)?;
            tc.add(gpu, (&launches, b), rows, &part(gamma, 0, rows * n2), 0)?;
        }
        // Rooms b of c and the cells are read for the last time: ring b
        // released behind this batch's launches.
        release(&ring[b], gpu.stream())?;
    }
    // Every copy in flight home before the ring's streams go.
    for s in 0..2 {
        drop(slots.take(s)?);
        drop(cell_slots.take(s)?);
        drop(a_slots.take(s)?);
    }
    let mut g = tc.finish(gpu, budget)?;
    lap("pass two: Γ, cells, ssgeri3", &mut stages);
    let eri3 = if split {
        let exchange = g.pop().expect("two accumulators");
        let coulomb = g.pop().expect("two accumulators");
        Eri3::Split { coulomb, exchange }
    } else {
        Eri3::Fused(g.pop().expect("one accumulator"))
    };
    Ok(TwoElectron {
        batches: batches.len(),
        stages,
        eri3,
        w_coulomb,
        w_exchange,
    })
}
