//! Partially contracted NEVPT2 of one state, class by class: the port of
//! the single-state half of `cpp-final:src/nevpt2/energy/pc.cpp`, its
//! README the spec, `docs/nevpt2/nevpt2.tex`'s "The PC energy" the
//! derivation. One class's energy, its cut and its amplitudes are
//! [`class_energy`], over the scratch [`scratch`] sizes; a state's inputs
//! are SC's [`EnergyInputs`], its classes SC's [`Class`] and its widths
//! SC's [`Batch`].
//!
//! # The solve
//!
//! Each SC class takes two quadratic forms of a slab row `x_t` over the
//! same two matrices, `N_t = x_tᵀ S x_t` and `H_t = x_tᵀ K x_t`; PC keeps
//! the span they contract, `E_t = −c b_tᵀ (K + Δ_t S)⁺ b_t` with
//! `b_t = S x_t`. S and K are the same for every tuple, so each class is
//! solved once (`solve_class`): S and K symmetrized, `S = V σ Vᵀ`, the
//! cut, `X = V_kept σ_kept^−½`, `K′ = Xᵀ K X = W λ Wᵀ`, `U = X W` and
//! `T = S U`. Each slab is then one einsum into that eigenbasis,
//! `y_t = Tᵀ x_t`, read back and finished on the host as
//! `E_t = −c Σ_k y_tk² / (λ_k + Δ_t)`.
//!
//! **The cut** drops S's modes at or below `max(1e-13, 100 ε √d)` of its
//! largest eigenvalue, `d` the class's basis size: there is no gap test and
//! no sign test. A metric with no positive eigenvalue is `Numerical`,
//! naming the class.
//!
//! | class | basis, `d` | S | K | slabs | `y` | Δ | c |
//! |---|---|---|---|---|---|---|---|
//! | Sijr | `p`, `n_act` | hdm1 | a3 | `[r,p,j,i]` | `rpji,pk->rjik` | `ε_r − ε_j − ε_i` | 2 direct − exchange, `(r, i, j)` its partner |
//! | Srsi | `p`, `n_act` | dm1 | k27 | `[r,s,i,p]`, `[s,r,i,p]` | `rsip,pk->rsik`, the exchange rows `srip,pk->rsik` | `ε_r + ε_s − ε_i` | 2 direct − exchange |
//! | Srs | `(p, q)`, `n_act²` | `rm2[p,q,b,a]` | a7 | `[r,s,q,p]` | `rsqp,pqk->rsk` | `ε_r + ε_s` | ½ |
//! | Sij | `(p, q)`, `n_act²` | hdm2 | a9 | `[q,p,i,j]` | `qpij,pqk->ijk` | `−ε_i − ε_j` | ½ |
//!
//! Each `y` string is the C++'s, T laid row-major `d × m` so its letters
//! read as the C++'s `t_operand`. Every tuple of a class is walked in
//! order (Sijr and Srsi over every ordered pair, as SC's "2 direct −
//! exchange"), so a class's amplitudes `g_tk = y_tk / (λ_k + Δ_t)` are
//! its tuples in its slab's row-major order, `m` a tuple.
//!
//! **The walk** builds the class's intermediates ([`make`]), the matrices
//! and their solve, then walks its batch axis a [`Batch`] at a time as
//! SC's: each step builds its slabs, contracts them against T into `y`
//! and reads `y` back. The finish is elementwise in the tuples, so a batch
//! only reassociates the class's sum. The batch is the caller's width, 0
//! the whole extent, or the widest the scratch and the host end hold
//! (`fb_core_gpu::budget::widest`), as SC's.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `solve_class`, `ClassSolve` at one state | the private `solve_class` |
//! | `pc_sijr`, `pc_srsi`, `pc_srs`, `pc_sij` at one state | [`class_energy`] of the class |
//! | `pc_sijr_matrices` … `pc_sij_matrices` with `own` | the class's [`make`] of its S and K |
//! | `PcClassEnergies`' `energies`, `dropped`, `cut`, `kept` of one class | [`ClassEnergy`] |
//! | `PcAmplitudes::Class`' `u` and `g` at one state | [`ClassEnergy::u`], [`ClassEnergy::g`] |
//!
//! **Not here**: Sr, Si and Sir, the intruder and round-off refusals, the
//! eight classes together, and the QD walk over pairs of states.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::turn_read;

use super::integrals::{Counts, ExtBlock, MoBlocks, slab};
use super::intermediates::{Intermediate, einsum, einsum_scratch, make};
use super::sc::{Batch, Class, EnergyInputs};
use crate::{OP_N, OP_T, RIGHT};

/// The cut's floor, relative to S's largest eigenvalue: the C++'s
/// `kPcTau`.
const TAU: f64 = 1e-13;
/// The cut's multiple of the eigenvalues' round-off `ε √d`: the C++'s
/// `kPcNoise`.
const NOISE: f64 = 100.0;

/// One class's PC answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// S's modes the cut drops: `d − m`.
    pub dropped: usize,
    /// The largest dropped eigenvalue of S over its largest, 0 with none
    /// dropped.
    pub cut: f64,
    /// The smallest kept eigenvalue of S over its largest.
    pub kept: f64,
    /// U, the eigenbasis of K over S's kept range, `d × m`
    /// column-major: `K U = S U diag(λ)`, `Uᵀ S U = 1`.
    pub u: Vec<f64>,
    /// The amplitudes `g_tk = y_tk / (λ_k + Δ_t)`, `m` a tuple, the
    /// tuples in the module's order.
    pub g: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
    fn none() -> ClassEnergy {
        ClassEnergy {
            energy: 0.0,
            dropped: 0,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
            g: Vec::new(),
        }
    }
}

/// A class's walk: its step and its scratch.
struct Plan {
    /// The batch's width, at most the extent.
    step: usize,
    /// Doubles on gpu0 and pinned.
    device: usize,
    pinned: usize,
}

/// The class's basis size `d` and the extent of its batch axis, or a
/// refusal for a class not here.
fn sizes(class: Class, counts: &Counts) -> Result<(usize, usize)> {
    let n = counts.act;
    let d = match class {
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sijrs => {
            return Err(Error::unsupported(
                "nevpt2 PC Sijrs: it is SC's, `sc::class_energy` of it",
            ));
        }
        Class::Sr | Class::Si | Class::Sir => {
            return Err(Error::unsupported(format!(
                "nevpt2 PC {class:?}: only Sijr, Srsi, Srs and Sij are built"
            )));
        }
    };
    let first = slabs(class)[0].0;
    Ok((d, first.shape(counts)[first.batch_axis()]))
}

/// The intermediates a class's S and K are, or are built from, in order.
fn matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Sijr => &[I::Hdm1, I::A3],
        Class::Srsi => &[I::K27],
        Class::Srs => &[I::Rm2, I::Rm3, I::A7],
        _ => &[I::Dm2b, I::Hdm2, I::Hdm3, I::A9],
    }
}

/// The slabs a class walks, and the C++'s string contracting each with T
/// into `y`.
fn slabs(class: Class) -> &'static [(ExtBlock, &'static str)] {
    match class {
        Class::Sijr => &[(ExtBlock::Sijr, "rpji,pk->rjik")],
        Class::Srsi => &[
            (ExtBlock::Srsi, "rsip,pk->rsik"),
            (ExtBlock::SrsiT, "srip,pk->rsik"),
        ],
        Class::Srs => &[(ExtBlock::Srs, "rsqp,pqk->rsk")],
        _ => &[(ExtBlock::Sij, "qpij,pqk->ijk")],
    }
}

/// A slab's extents over a batch of `nb`.
fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// `y`'s extents at a batch of `nb` and `m` kept modes: the tuples', then
/// `m`.
fn y_dims(class: Class, c: &Counts, nb: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr => [nb, c.core, c.core, m].to_vec(),
        Class::Srsi => [nb, c.virt, c.core, m].to_vec(),
        Class::Srs => [nb, c.virt, m].to_vec(),
        _ => [nb, c.core, m].to_vec(),
    }
}

/// The tuples of a batch of `nb`.
fn tuples(class: Class, c: &Counts, nb: usize) -> usize {
    y_dims(class, c, nb, 1).iter().product()
}

/// T's extents, row-major `d × m`: the basis's active indices, then `m`.
fn t_dims(d: usize, n: usize, m: usize) -> Vec<usize> {
    if d == n {
        [n, m].to_vec()
    } else {
        [n, n, m].to_vec()
    }
}

/// Srs's metric, `S[pq, ab] = rm2[p, q, b, a]`.
const SRS_METRIC: &str = "pqba->pqab";

/// The `(device, pinned)` doubles of scratch [`class_energy`] takes for
/// `class` over `counts` at `batch` ([`Batch::Budget`]'s least, a batch
/// of one), `lwork` syevd's work at every order up to the class's basis
/// size (`n_act` for Sijr and Srsi, `n_act²` for Srs and Sij):
/// `fb_core_gpu::device::syevd_lwork(1..=d, …)`. On gpu0: the class's
/// intermediates and T, then the largest of their builds' scratch, the
/// solve's (S, K, V, X, K X, W and U, `d²` each, three `d` vectors and the
/// work) and the walk's (its slabs, its `y` and their contraction); pinned,
/// U or the largest `y`. Beside them [`class_energy`] takes one `i32` on
/// gpu0 and one pinned, the eigensolves' flag.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc::scratch;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Srs, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = scratch(Class::Srs, &counts, Batch::Width(1), 64).unwrap();
/// assert!(one <= whole);
/// assert_eq!(scratch(Class::Srs, &counts, Batch::Budget, 64).unwrap().0, one);
/// // Sr, Si and Sir are not built here; Sijrs is SC's.
/// assert!(scratch(Class::Sr, &counts, Batch::Width(0), 64).is_err());
/// ```
///
/// # Errors
/// `Unsupported` for Sr, Si, Sir and Sijrs; `InvalidConfig` for a
/// contraction past the BLAS's 32-bit dispatch.
pub fn scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width, lwork).map(|p| (p.device, p.pinned))
}

fn plan(class: Class, counts: &Counts, width: usize, lwork: usize) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts)?;
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let mut work = lwork;
    if class == Class::Srs {
        work = work.max(einsum_scratch(SRS_METRIC, &[&[n; 4]], &[n; 4])?);
    }
    let solve = 7 * d * d + 3 * d + work;
    let halves = slabs(class).len();
    let y = halves * tuples(class, counts, step) * d;
    let (mut slabs_len, mut contract) = (0, 0);
    for &(block, spec) in slabs(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(d, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_dims(class, counts, step, d))?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: made + d * d + build.max(solve).max(walk),
        pinned: (d * d).max(y),
    })
}

/// The widest batch whose [`plan`] fits `room`, `(device, pinned)`
/// doubles (SC's "The batch").
fn fit(class: Class, counts: &Counts, lwork: usize, room: (usize, usize)) -> Result<usize> {
    let extent = sizes(class, counts)?.1;
    let widths: Vec<usize> = (1..=extent.max(1)).collect();
    let bytes = |d: usize| d.saturating_mul(size_of::<f64>());
    let room_bytes = (bytes(room.0) as u64, bytes(room.1) as u64);
    let fits = widest(&widths, room_bytes, |w| {
        plan(class, counts, w, lwork).map_or((usize::MAX, usize::MAX), |p| {
            (bytes(p.device), bytes(p.pinned))
        })
    });
    fits.ok_or_else(|| {
        let least = plan(class, counts, 1, lwork).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 PC {class:?}: a batch of one row takes {} doubles of scratch and {} of its \
             host end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}

/// `class`'s PC energy, cut and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, its slabs `batch` of its batch axis at a
/// time, each read back through the host end `host` (the module's "The
/// walk"). `scratch` and `host` hold [`scratch`]'s doubles at syevd's work
/// over the class's orders, which this queries on `gpu`; `info` and
/// `host_info` one `i32` each, the eigensolves' flag. It synchronizes
/// twice for the solve and once a slab.
///
/// # Errors
/// `Unsupported` for Sr, Si, Sir and Sijrs; `InvalidConfig` for `scratch`
/// or `host` under [`scratch`]'s, or a contraction past the BLAS's 32-bit
/// dispatch, before anything is enqueued; `Numerical` naming the class for
/// a failed eigensolve or a metric with no positive eigenvalue; an
/// intermediate's, a slab's, a contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    matches!(class, Class::Sijr | Class::Srsi) || inputs.dm3.len() == counts.act.pow(6),
    "Srs's and Sij's dm3 is n_act⁶"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[allow(
    clippy::too_many_arguments,
    reason = "the blocks, the state and the four tenants"
)]
#[track_caller]
pub fn class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (d, extent) = sizes(class, counts)?;
    if tuples(class, counts, extent) == 0 {
        return Ok(ClassEnergy::none());
    }
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, lwork, (scratch.len(), host_len))?,
    };
    let plan = plan(class, counts, width, lwork)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: its scratch is {} doubles and its host end {}, under the {} and \
             {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    walk.class(class, blocks, plan.step, scratch, info)
}

/// A class's solve, on the host: λ, the cut, and U.
struct Solved {
    /// K′'s eigenvalues, ascending, `m` of them.
    lambda: Vec<f64>,
    dropped: usize,
    cut: f64,
    kept: f64,
    /// U, `d × m` column-major.
    u: Vec<f64>,
}

/// What every step of a walk reads.
struct Walk<'w, 'a, H, I> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    inputs: &'w EnergyInputs<'a>,
    host: &'w mut Option<H>,
    host_info: &'w mut Option<I>,
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// `f` of `src` read back through the host end.
    #[track_caller]
    fn read<R>(&mut self, src: &impl DeviceSlice<f64>, f: impl FnOnce(&[f64]) -> R) -> Result<R> {
        let end = crate::home(self.host, "nevpt2 PC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// An eigensolve's values `src` read back with its flag `info`, a
    /// failed one `Numerical` naming the class and `what` it solved.
    #[track_caller]
    fn eigen(
        &mut self,
        class: Class,
        what: &str,
        src: &impl DeviceSlice<f64>,
        info: &impl DeviceSlice<i32>,
    ) -> Result<Vec<f64>> {
        let end = crate::home(self.host, "nevpt2 PC's");
        let flag = crate::home(self.host_info, "nevpt2 PC's flag");
        let on = self.gpu.stream();
        let read = on
            .download(end, src)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..src.len()].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its {what} returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = crate::home(self.host, "nevpt2 PC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// The class: its intermediates, its solve, then its walk.
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        blocks: &MoBlocks<impl DeviceSlice<f64>>,
        step: usize,
        scratch: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<ClassEnergy> {
        let gpu = self.gpu;
        let counts = self.counts;
        let n = counts.act;
        let (d, extent) = sizes(class, counts)?;
        let inputs = *self.inputs;
        let built = matrices(class);
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut t, mut region) = split_at_mut(&mut rest, d * d);

        // The intermediates, each after those it reads.
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(&mut made, at);
            let mut offset = 0;
            let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
                .iter()
                .zip(&lens)
                .map(|(&b, &len)| {
                    offset += len;
                    (b, part(&done, offset - len, len))
                })
                .collect();
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, &mut region)?;
            at += lens[k];
        }
        let made = part(&made, 0, made_len);
        let get = |which: Intermediate| -> Part<'_, f64> {
            let at: usize = built
                .iter()
                .zip(&lens)
                .take_while(|(b, _)| **b != which)
                .map(|(_, len)| len)
                .sum();
            part(&made, at, which.len(n))
        };
        use Intermediate as I;
        let (s, k) = match class {
            Class::Sijr => (get(I::Hdm1), get(I::A3)),
            Class::Srsi => (inputs.dm1, get(I::K27)),
            Class::Srs => (get(I::Rm2), get(I::A7)),
            _ => (get(I::Hdm2), get(I::A9)),
        };
        let solved = self.solve_class(class, s, k, d, &mut t, &mut region, info)?;
        let m = solved.lambda.len();

        // The walk.
        let tp = part(&t, 0, d * m);
        let td = t_dims(d, n, m);
        let mut energy = 0.0;
        let mut g = Vec::new();
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let nb = b1 - b0;
            let count = tuples(class, counts, nb) * m;
            let out = y_dims(class, counts, nb, m);
            let walked = slabs(class);
            let (mut y, mut rest) = split_at_mut(&mut region, walked.len() * count);
            gpu.stream().zero(&mut y)?;
            for (h, &(block, spec)) in walked.iter().enumerate() {
                let dims = slab_dims(block, counts, nb);
                let len = dims.iter().product();
                let (mut x, mut work) = split_at_mut(&mut rest, len);
                slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
                let ops = [(part(&x, 0, len), &dims[..]), (tp, &td[..])];
                let mut yh = part_mut(&mut y, h * count, count);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yh, &out), &mut work)?;
            }
            let inputs = self.inputs;
            let lambda = &solved.lambda;
            self.read(&part(&y, 0, walked.len() * count), |y| {
                finish(
                    counts,
                    inputs,
                    class,
                    (b0, b1),
                    y,
                    lambda,
                    &mut energy,
                    &mut g,
                );
            })?;
            b0 = b1;
        }
        Ok(ClassEnergy {
            energy,
            dropped: solved.dropped,
            cut: solved.cut,
            kept: solved.kept,
            u: solved.u,
            g,
        })
    }

    /// The C++'s `solve_class` (the module's "The solve") over the metric
    /// `s` and the Dyall block `k`, row-major `d × d` (Srs's `s` its rm2,
    /// permuted first), into T, row-major `d × m`, in `t`; `region` the
    /// rest of the scratch. It reads σ and λ back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the class, its matrices and its tenants"
    )]
    #[track_caller]
    fn solve_class(
        &mut self,
        class: Class,
        s: Part<'_, f64>,
        k: Part<'_, f64>,
        d: usize,
        t: &mut impl DeviceSliceMut<f64>,
        region: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let gpu = self.gpu;
        let n = self.counts.act;
        let dispatch = |x: usize| {
            i32::try_from(x).map_err(|_| {
                Error::config(format!(
                    "nevpt2 PC {class:?}: a basis of {x} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let di = dispatch(d)?;
        let d2 = d * d;
        let (mut s_sym, mut rest) = split_at_mut(region, d2);
        let (mut k_sym, mut rest) = split_at_mut(&mut rest, d2);
        let (mut v, mut rest) = split_at_mut(&mut rest, d2);
        let (mut x, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kx, mut rest) = split_at_mut(&mut rest, d2);
        let (mut w, mut rest) = split_at_mut(&mut rest, d2);
        let (mut u, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sigma, mut rest) = split_at_mut(&mut rest, d);
        let (mut lambda, mut rest) = split_at_mut(&mut rest, d);
        let (mut inv, mut work) = split_at_mut(&mut rest, d);

        // S and K symmetrized: ½ (A + Aᵀ), which row-major is its
        // column-major self.
        let s = if class == Class::Srs {
            gpu.stream().zero(&mut v)?;
            let all = [n; 4];
            einsum(
                gpu,
                SRS_METRIC,
                &[(s, &all[..])],
                None,
                1.0,
                (&mut v, &all),
                &mut work,
            )?;
            part(&v, 0, d2)
        } else {
            s
        };
        gpu.geam(OP_N, OP_T, di, di, 0.5, &s, di, 0.5, &s, di, &mut s_sym, di)?;
        gpu.geam(OP_N, OP_T, di, di, 0.5, &k, di, 0.5, &k, di, &mut k_sym, di)?;

        // S = V diag(σ) Vᵀ, σ ascending, so the dropped modes are a prefix.
        gpu.stream().copy_device(&mut v, &s_sym)?;
        self.eigensolve(class, d, &mut v, &mut sigma, &mut work, info)?;
        let sigma = self.eigen(class, "metric", &sigma, info)?;
        let s_max = sigma[d - 1];
        if s_max.is_nan() || s_max <= 0.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is \
                 {s_max:e})"
            )));
        }
        let round_off = f64::EPSILON * (d as f64).sqrt();
        let cut = TAU.max(NOISE * round_off) * s_max;
        let dropped = sigma.iter().take_while(|&&e| e <= cut).count();
        let m = d - dropped;
        let mi = dispatch(m)?;

        // X = V_kept diag(σ_kept^−½), d × m column-major: V's last m
        // columns.
        let kept = &sigma[dropped..];
        let mut inv = part_mut(&mut inv, 0, m);
        self.put(&mut inv, kept.iter().map(|e| 1.0 / e.sqrt()))?;
        let v_kept = part(&v, dropped * d, d * m);
        gpu.dgmm(RIGHT, di, mi, &v_kept, di, &inv, &mut x, di)?;

        // K′ = Xᵀ K X, m × m, then K′ = W diag(λ) Wᵀ in place.
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k_sym, di, &x, di, 0.0, &mut kx, di,
        )?;
        let mut w = part_mut(&mut w, 0, m * m);
        gpu.gemm(
            OP_T, OP_N, mi, mi, di, 1.0, &x, di, &kx, di, 0.0, &mut w, mi,
        )?;
        let mut lambda = part_mut(&mut lambda, 0, m);
        self.eigensolve(class, m, &mut w, &mut lambda, &mut work, info)?;

        // U = X W, d × m column-major; T = S U, laid row-major d × m: the
        // column-major m × d Uᵀ S.
        gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &x, di, &w, mi, 0.0, &mut u, di)?;
        gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &s_sym, di, 0.0, t, mi)?;
        let lambda = self.eigen(class, "Dyall block over the kept metric", &lambda, info)?;
        let u = self.read(&part(&u, 0, d * m), <[f64]>::to_vec)?;
        Ok(Solved {
            lambda,
            dropped,
            cut: if dropped > 0 {
                sigma[dropped - 1] / s_max
            } else {
                0.0
            },
            kept: sigma[dropped] / s_max,
            u,
        })
    }

    /// `a = V diag(w) Vᵀ` in place at order `order`, its work checked
    /// against the solver's query first.
    #[track_caller]
    fn eigensolve(
        &self,
        class: Class,
        order: usize,
        a: &mut impl DeviceSliceMut<f64>,
        w: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        let need = self.gpu.syevd_lwork(order)?;
        if work.len() < need {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: syevd at order {order} takes {need} doubles of work, and \
                 its scratch holds {}",
                work.len()
            )));
        }
        self.gpu.syevd(order, a, w, work, info)
    }
}

/// One read's share of a class: its `y` rows (Srsi's exchange rows after
/// them), each tuple's Δ over the batch `[b0, b1)`, the class's sum
/// `−c Σ_k y_tk² / (λ_k + Δ_t)` (Sijr's and Srsi's `2 y_t² − y_t y_t′`)
/// added into `energy`, and each amplitude appended to `g`.
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its read and what it sums into"
)]
fn finish(
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: &mut Vec<f64>,
) {
    let (nc, nv, m) = (counts.core, counts.virt, lambda.len());
    let (ec, ev) = (inputs.e_core, inputs.e_virt);
    let row = |t: usize| &y[t * m..(t + 1) * m];
    let mut add = |own: &[f64], partner: Option<&[f64]>, c: f64, delta: f64| {
        for (k, (&yk, &l)) in own.iter().zip(lambda).enumerate() {
            let den = l + delta;
            *energy -= match partner {
                Some(p) => (2.0 * yk * yk - yk * p[k]) / den,
                None => c * yk * yk / den,
            };
            g.push(yk / den);
        }
    };
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let partner = Some(row(at(r, i, j)));
                        add(row(at(r, j, i)), partner, 1.0, e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let exchange = (b1 - b0) * nv * nc;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        add(row(t), Some(row(exchange + t)), 1.0, e_r + e_s - e_i);
                    }
                }
            }
        }
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    add(row(r * nv + s), None, 0.5, e_r + e_s);
                }
            }
        }
        _ => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    add(row(i * nc + j), None, 0.5, -(e_i + e_j));
                }
            }
        }
    }
}
