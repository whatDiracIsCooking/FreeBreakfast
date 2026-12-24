//! Srsi's reverse walk on the device (milestone 118): the host loops of
//! `fb_mcscf_gpu::nevpt2::pc_adjoint`'s reverse walk at Srsi, each beside
//! a kernel over y where the walk's einsum leaves it.
//!
//! - [`host::finish`] is `mcscf/gpu/src/nevpt2/pc.rs`'s `finish_shifted`
//!   at `Class::Srsi` as the reverse walk calls it (no amplitudes, bra or
//!   shift), with its `Poles`: the energy and the poles of one batch from
//!   y on the host, after the walk's download.
//! - [`finish`] is the same on the device (`kernels/finish.cu`): the
//!   batch's energy, the scale of its bar and its poles, six doubles down
//!   in place of y's rows.
//!
//! A kernel is a `kernels/<name>.cu` with its C ABI in `kernels/<name>.h`
//! (`build.rs` compiles every one into `libfb_srsi_reverse.so`), its
//! entry points declared here and wrapped as a function over
//! `fb_core_gpu`'s slices, and its harness a `src/bin/<name>.rs`.

#![allow(
    clippy::disallowed_methods,
    reason = "a harness outside the step layer: its copies and timers wait on the stream by design"
)]

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, launch_status, write_address,
};
use fb_kernel_abi::fb_launch_status;
use wwr_sys::wwr_stream;

/// The fields of [`finish`]'s `out` (`FB_SRSI_FINISH_FIELDS`).
pub const FIELDS: usize = 6;

/// The rows of [`finish`]'s partials (`FB_SRSI_FINISH_BLOCKS`): it takes
/// `FIELDS * BLOCKS` doubles of scratch.
pub const BLOCKS: usize = 2048;

/// `pc.rs`'s `NOISE`: the uniform walk's round-off level is `NOISE ε √dim`.
const NOISE: f64 = 100.0;

unsafe extern "C" {
    /// finish.cu: Srsi's finish over the batch `[b0, b0 + nb)` of `nv`
    /// virtual and `nc` core orbitals at `m` modes, into `out`'s
    /// [`FIELDS`] doubles, `partials` its scratch.
    fn fb_srsi_finish(
        stream: wwr_stream,
        nb: i32,
        nv: i32,
        nc: i32,
        m: i32,
        b0: i32,
        y: *const f64,
        lambda: *const f64,
        ev: *const f64,
        ec: *const f64,
        has_dead: i32,
        dead: f64,
        partials: *mut f64,
        out: *mut f64,
    ) -> fb_launch_status;
}

/// One batch's orbitals: `nc` core, `nv` virtual, `m` modes, the virtual
/// rows `[b0, b0 + nb)`.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    /// Core orbitals.
    pub nc: usize,
    /// Virtual orbitals.
    pub nv: usize,
    /// Modes, λ's length.
    pub m: usize,
    /// The batch's first virtual row.
    pub b0: usize,
    /// Its virtual rows.
    pub nb: usize,
}

impl Batch {
    /// The batch's tuples `(r, s, i)`.
    pub fn tuples(&self) -> usize {
        self.nb * self.nv * self.nc
    }

    /// y's doubles: the direct rows, then the exchange rows.
    pub fn y_len(&self) -> usize {
        2 * self.tuples() * self.m
    }
}

/// What a batch's finish forms: the energy `−Σ (2y² − y y_x) / D`, the
/// live modes' count, and the poles' smallest `|D|` (infinite with none),
/// largest `|y / D|` and largest `|D|`, each a NaN where a NaN was added.
#[derive(Clone, Copy, Debug)]
pub struct Finish {
    /// The batch's energy.
    pub energy: f64,
    /// The modes `Poles::live` counts.
    pub live: u64,
    /// `Poles::nearest`.
    pub nearest: f64,
    /// The strongest amplitude's magnitude.
    pub strongest: f64,
    /// The largest `|D|`.
    pub largest: f64,
}

/// `Poles::uniform(dim)`'s dead level: a mode whose numerators are at most
/// this times its tuple's largest carries nothing.
pub fn noise_floor(dim: usize) -> f64 {
    NOISE * f64::EPSILON * (dim as f64).sqrt()
}

/// The host path, as the reverse walk runs it today.
pub mod host {
    use super::{Batch, Finish};

    /// `pc.rs`'s `Poles`, the fields `finish` adds to, with the live count.
    struct Poles {
        nearest: (f64, f64),
        strongest: (f64, f64),
        largest: f64,
        dead: Option<f64>,
        live: u64,
    }

    impl Poles {
        /// `Poles::live`.
        fn live(&self, y: f64, partner: Option<f64>, scale: f64) -> bool {
            self.dead.is_none_or(|dead| {
                let floor = dead * scale;
                y.abs() > floor || partner.is_some_and(|p| p.abs() > floor) || y.is_nan()
            })
        }

        /// `Poles::add`.
        fn add(&mut self, den: f64, g: f64) {
            if den.is_nan() || den.abs() < self.nearest.0.abs() {
                self.nearest = (den, g);
            }
            if g.is_nan() || g.abs() > self.strongest.1.abs() {
                self.strongest = (den, g);
            }
            self.largest = self.largest.max(den.abs());
            self.live += 1;
        }
    }

    /// `finish_shifted`'s Srsi arm with `g`, `bra` and `shift` `None`, over
    /// the batch's `y` (its direct rows, then its exchange rows), `λ` and
    /// the orbital energies `ec`, `ev`; `dead` is `Poles::uniform`'s level,
    /// `None` for `Poles::new` (the reverse walk's).
    pub fn finish(
        batch: Batch,
        y: &[f64],
        lambda: &[f64],
        (ec, ev): (&[f64], &[f64]),
        dead: Option<f64>,
    ) -> Finish {
        let Batch { nc, nv, b0, nb, .. } = batch;
        let m = lambda.len();
        let mut energy = 0.0;
        let mut poles = Poles {
            nearest: (f64::INFINITY, 0.0),
            strongest: (0.0, 0.0),
            largest: 0.0,
            dead,
            live: 0,
        };
        let row = |t: usize| &y[t * m..(t + 1) * m];
        let mut add = |t: usize, partner: usize, delta: f64| {
            let own = row(t);
            let partner = row(partner);
            let scale = own
                .iter()
                .chain(partner)
                .fold(0.0_f64, |a, y| a.max(y.abs()));
            for (k, (&yk, &l)) in own.iter().zip(lambda).enumerate() {
                if !poles.live(yk, Some(partner[k]), scale) {
                    continue;
                }
                let den = l + delta;
                energy -= (2.0 * yk * yk - yk * partner[k]) / den;
                let gk = yk / den;
                poles.add(den, gk);
            }
        };
        let exchange = nb * nv * nc;
        for (r, &e_r) in ev[b0..b0 + nb].iter().enumerate() {
            for (s, &e_s) in ev.iter().enumerate() {
                for (i, &e_i) in ec.iter().enumerate() {
                    let t = (r * nv + s) * nc + i;
                    add(t, exchange + t, e_r + e_s - e_i);
                }
            }
        }
        Finish {
            energy,
            live: poles.live,
            nearest: poles.nearest.0.abs(),
            strongest: poles.strongest.1.abs(),
            largest: poles.largest,
        }
    }
}

/// [`host::finish`] on the device, queued on `gpu`'s stream: over `y`,
/// `lambda`, `ev` and `ec` on the device, into `out`'s [`FIELDS`]
/// doubles, `Σ (2y² − y y_x) / D`, `Σ (2y² + |y y_x|) / |D|` (the scale of
/// the energy's bar), the live count, the smallest `|D|`, the largest
/// `|y / D|` and the largest `|D|`; `partials` holds `FIELDS * BLOCKS`.
///
/// # Errors
/// A buffer too short for the batch, a dimension past `i32`, or the
/// launch's status.
#[allow(
    clippy::too_many_arguments,
    reason = "the batch, its inputs and its outputs"
)]
pub fn finish(
    gpu: &GpuResources,
    batch: Batch,
    y: &impl DeviceSlice<f64>,
    lambda: &impl DeviceSlice<f64>,
    (ec, ev): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    dead: Option<f64>,
    partials: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Batch { nc, nv, m, b0, nb } = batch;
    let fits = |x: usize| i32::try_from(x).is_ok();
    if y.len() < batch.y_len()
        || lambda.len() != m
        || ec.len() != nc
        || ev.len() != nv
        || b0 + nb > nv
        || partials.len() < FIELDS * BLOCKS
        || out.len() < FIELDS
        || ![nc, nv, m, b0, nb].into_iter().all(fits)
    {
        return Err(Error::config(format!(
            "srsi finish: {batch:?} over y {}, λ {}, ec {}, ev {}, partials {}, out {}",
            y.len(),
            lambda.len(),
            ec.len(),
            ev.len(),
            partials.len(),
            out.len()
        )));
    }
    let (partials, out) = (write_address(partials), write_address(out));
    let stream = gpu.stream().raw();
    // SAFETY: y holds the batch's direct and exchange rows, λ m doubles,
    // ec and ev nc and nv, partials and out what the kernel writes (each
    // checked above); every dimension fits an i32.
    let launch = || unsafe {
        fb_srsi_finish(
            stream,
            nb as i32,
            nv as i32,
            nc as i32,
            m as i32,
            b0 as i32,
            y.as_ptr(),
            lambda.as_ptr(),
            ev.as_ptr(),
            ec.as_ptr(),
            i32::from(dead.is_some()),
            dead.unwrap_or(0.0),
            partials,
            out,
        )
    };
    launch_status("fb_srsi_finish", launch)
}

/// [`finish`]'s `out`, read back: the batch's [`Finish`] and the scale of
/// its energy's bar.
pub fn read_out(out: &[f64]) -> (Finish, f64) {
    (
        Finish {
            energy: -out[0],
            live: out[2] as u64,
            nearest: out[3],
            strongest: out[4],
            largest: out[5],
        },
        out[1],
    )
}

/// What a harness runs on: GPU 0's resources, locked, and a budget its
/// buffers are charged to.
pub struct Card<'a> {
    /// GPU 0's stream and BLAS.
    pub gpu: &'a GpuResources,
    /// The budget every buffer is charged to.
    pub budget: &'a Budget<'a>,
}

/// Runs `f` on GPU 0, the library checked first.
///
/// # Panics
/// A library that fails its load check, or a ledger that cannot be made:
/// the harness cannot start.
pub fn with_card<R>(f: impl FnOnce(&Card<'_>) -> R) -> R {
    fb_core_gpu::check_library().expect("libfb_core_kernels");
    let caps = Caps::read(&[0], &[None], None, Backing::Real).expect("GPU 0's caps");
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    f(&Card {
        gpu: &gpu,
        budget: &budget,
    })
}

impl Card<'_> {
    /// `values` on the device, synced.
    ///
    /// # Errors
    /// A failed copy.
    pub fn upload(&self, values: &[f64]) -> Result<DeviceBuf<f64>> {
        let mut buf = self.budget.device::<f64>(0, values.len().max(1));
        let mut staged = self.budget.pinned::<f64>(0, values.len().max(1));
        staged[..values.len()].copy_from_slice(values);
        drop(self.gpu.stream().upload(&mut buf, staged)?.sync()?);
        Ok(buf)
    }

    /// `len` doubles on the device, unset.
    pub fn alloc(&self, len: usize) -> DeviceBuf<f64> {
        self.budget.device::<f64>(0, len.max(1))
    }
}
