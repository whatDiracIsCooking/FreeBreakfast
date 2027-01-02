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
//! - [`host::Terms`] is `pc_adjoint.rs`'s `Terms::walk` at `Class::Srsi`:
//!   the multipliers' seed-free terms, the bras' couplings and the
//!   orbital energies' bars' terms of one batch, on the host after the
//!   walk's download, before their upload.
//! - [`terms`] is the same on the device (`kernels/terms.cu`): its rows
//!   left on the card where the seeds' gemms read them, its sums in a
//!   buffer of [`sums_len`] doubles.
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

    /// terms.cu: Srsi's multipliers' terms over the batch `[b0, b0 + nb)`
    /// with `nbra` bras, into `a_terms` (`g`, each `g_I`), `y_terms` (`p`,
    /// each `q_I`), `w` and `delta`, and `sums` ([`sums_len`]), `dots` its
    /// scratch ([`dots_len`]).
    fn fb_srsi_terms(
        stream: wwr_stream,
        nb: i32,
        nv: i32,
        nc: i32,
        m: i32,
        b0: i32,
        nbra: i32,
        y: *const f64,
        ys: *const f64,
        lambda: *const f64,
        ev: *const f64,
        ec: *const f64,
        a_terms: *mut f64,
        y_terms: *mut f64,
        w: *mut f64,
        delta: *mut f64,
        dots: *mut f64,
        sums: *mut f64,
    ) -> fb_launch_status;
}

/// The signed outputs of [`terms`]'s sums at `nbra` bras over `nc` core
/// and `nv` virtual orbitals: the core orbitals' bars' terms, the ket's
/// then each bra's (`(1 + nbra) nc`), the virtual orbitals' laid the same
/// (`(1 + nbra) nv`), then each bra's coupling; `sums` holds twice this,
/// each output's sum of absolute terms after the signed ones.
pub fn outputs(nbra: usize, nc: usize, nv: usize) -> usize {
    (1 + nbra) * (nc + nv) + nbra
}

/// [`terms`]'s `sums`' doubles.
pub fn sums_len(nbra: usize, nc: usize, nv: usize) -> usize {
    2 * outputs(nbra, nc, nv)
}

/// [`terms`]'s scratch over `batch` at `nbra` bras
/// (`2 FB_SRSI_TERMS_DOT_ROWS(nbra)` doubles a tuple).
pub fn dots_len(batch: Batch, nbra: usize) -> usize {
    2 * (1 + 2 * nbra) * batch.tuples()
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

/// The harnesses' seeded inputs: L-RSB's shapes, the real run's orbital
/// energies' ranges, and the generator.
pub mod inputs {
    /// L-RSB's core orbitals; with its virtual orbitals and Srsi's modes:
    /// SA(2)-CAS(12,12), `d = 2n = 24`, none dropped (`02_energy/run.log`:
    /// "Srsi … (0 dropped)").
    pub const NC: usize = 87;
    /// L-RSB's virtual orbitals.
    pub const NV: usize = 431;
    /// Srsi's modes at L-RSB.
    pub const M: usize = 24;

    /// The reverse walk's batch width at L-RSB: 14 batches a sweep
    /// (`walks.md`'s 112 slabs over 4 sweeps, 2 a batch), the smallest width
    /// that makes 14 of 431.
    pub const WIDTH: usize = 31;

    /// The real run's orbital energies' ranges, hartree
    /// (`.temp/nevpt2/rsb/sim/261213/02_energy/out/casscf_orbital_energies.npy`):
    /// its 87 core and 431 virtual orbitals.
    pub const CORE: (f64, f64) = (-15.745956253932055, -0.5062681689644362);
    /// The virtual orbitals' range, as the core's.
    pub const VIRT: (f64, f64) = (0.06862656062365473, 3.3629205848359818);

    /// λ's range, chosen to match the run's active orbital energies
    /// `[-0.568, 0.209]`: Srsi's λ are the active space's one-particle levels.
    pub const LAMBDA: (f64, f64) = (-0.5681395232634243, 0.20878367107626006);

    /// The unit round-off, `2⁻⁵³`.
    pub const U: f64 = f64::EPSILON / 2.0;

    /// A fixed LCG: the next value in `[0, 1)`, 53 random bits.
    pub struct Lcg(pub u64);

    impl Lcg {
        /// The next value in `[0, 1)`.
        pub fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }

        /// The next value in `[lo, hi)`.
        pub fn within(&mut self, (lo, hi): (f64, f64)) -> f64 {
            lo + (hi - lo) * self.unit()
        }

        /// `n` values in `range`.
        pub fn fill(&mut self, n: usize, range: (f64, f64)) -> Vec<f64> {
            (0..n).map(|_| self.within(range)).collect()
        }
    }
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

    /// `pc_adjoint.rs`'s `Terms`, its fields as the walk lends them from
    /// its host end: the ket's `g`, each bra's `g_I`, the ket's `ȳ` on its
    /// own rows `p`, each bra's term of it `q`, the ket's weights `w`, each
    /// bra's `y`, the bras' couplings and the orbitals' bars' terms, the
    /// ket's then each bra's.
    pub struct Terms<'b> {
        /// The ket's own amplitudes `g = y / (λ + Δ)`.
        pub g: &'b mut [f64],
        /// Each bra's `g_I`.
        pub gb: &'b mut [f64],
        /// The ket's `ȳ` on its own rows at a unit weight.
        pub p: &'b mut [f64],
        /// Each bra's term of it.
        pub q: &'b mut [f64],
        /// The ket's weights.
        pub w: &'b mut [f64],
        /// Each bra's `y`, the read's rows each.
        pub ys: &'b [f64],
        /// Each bra's coupling, added onto.
        pub couplings: &'b mut [f64],
        /// The core orbitals' bars, a term's at its index times their count.
        pub core_bar: &'b mut [f64],
        /// The virtual orbitals', laid as the core's.
        pub virt_bar: &'b mut [f64],
    }

    impl Terms<'_> {
        /// `Terms::walk` at `Class::Srsi` (`Pair::Exchange`, `each_tuple`'s
        /// Srsi arm in line): the read `y` of `batch` (its direct rows,
        /// then its exchange rows) over the modes `λ`.
        pub fn walk(
            &mut self,
            batch: Batch,
            y: &[f64],
            lambda: &[f64],
            (ec, ev): (&[f64], &[f64]),
        ) {
            let Batch { nc, nv, b0, nb, .. } = batch;
            let m = lambda.len();
            let rows = self.g.len();
            let mut each = |t: usize, delta: f64, virt: &[usize], core: &[usize]| {
                let o = t * m;
                let yo = &y[o..o + m];
                let w_out = &mut self.w[o..o + m];
                let (g_out, p_out) = (&mut self.g[o..o + m], &mut self.p[o..o + m]);
                let mut own = 0.0;
                for (k, &l) in lambda.iter().enumerate() {
                    let den = l + delta;
                    let g = yo[k] / den;
                    let gx = y[rows + o + k] / den;
                    let (w, p) = (2.0 * g - gx, -(4.0 * g - gx));
                    (g_out[k], w_out[k], p_out[k]) = (g, w, p);
                    own += g * w;
                }
                for &v in virt {
                    self.virt_bar[v] += own;
                }
                for &i in core {
                    self.core_bar[i] -= own;
                }
                for r in 0..self.couplings.len() {
                    let at = r * rows + o;
                    let yb = &self.ys[at..at + m];
                    let mut coupling = self.couplings[r];
                    let mut bra = 0.0;
                    for (k, &l) in lambda.iter().enumerate() {
                        let gb = yb[k] / (l + delta);
                        self.gb[at + k] = gb;
                        self.q[at + k] = -2.0 * gb;
                        coupling -= yb[k] * w_out[k];
                        bra += gb * w_out[k];
                    }
                    self.couplings[r] = coupling;
                    for &v in virt {
                        self.virt_bar[(1 + r) * nv + v] += bra;
                    }
                    for &i in core {
                        self.core_bar[(1 + r) * nc + i] -= bra;
                    }
                }
            };
            for r in 0..nb {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        let delta = ev[b0 + r] + e_s - e_i;
                        each(t, delta, &[b0 + r, s], &[i]);
                    }
                }
            }
        }
    }

    /// `pc_adjoint.rs`'s `deltas` at `Class::Srsi`: each tuple's
    /// `e_r + e_s − e_i` into `into`, in the walk's host end.
    pub fn deltas(batch: Batch, (ec, ev): (&[f64], &[f64]), into: &mut [f64]) {
        let Batch { b0, nb, .. } = batch;
        let all = ev[b0..b0 + nb].iter().flat_map(|&e_r| {
            ev.iter()
                .flat_map(move |&e_s| ec.iter().map(move |&e_i| e_r + e_s - e_i))
        });
        for (to, d) in into.iter_mut().zip(all) {
            *to = d;
        }
    }
}

/// [`host::Terms::walk`] on the device, queued on `gpu`'s stream, over
/// `y` (the batch's direct then exchange rows), `ys` (`nbra` bras' rows),
/// `lambda`, `ev` and `ec`: into `a_terms` the ket's `g` then each bra's
/// `g_I`, into `y_terms` the ket's `p` then each bra's `q_I`, into `w`
/// the ket's weights and into `delta` each tuple's Δ, each laid as the
/// walk's host end lays them; into `sums` the batch's [`outputs`] (the
/// terms the host adds onto its orbital bars and couplings, which are not
/// added to here) and their sums of absolute terms. `dots` holds
/// [`dots_len`].
///
/// # Errors
/// A buffer too short for the batch, a dimension past `i32`, or the
/// launch's status.
#[allow(
    clippy::too_many_arguments,
    reason = "the batch, its inputs and its outputs"
)]
pub fn terms(
    gpu: &GpuResources,
    (batch, nbra): (Batch, usize),
    (y, ys): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    lambda: &impl DeviceSlice<f64>,
    (ec, ev): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (a_terms, y_terms): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (w, delta): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    dots: &mut impl DeviceSliceMut<f64>,
    sums: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Batch { nc, nv, m, b0, nb } = batch;
    let rows = batch.tuples() * m;
    let fits = |x: usize| i32::try_from(x).is_ok();
    if y.len() < batch.y_len()
        || ys.len() < nbra * rows
        || lambda.len() != m
        || ec.len() != nc
        || ev.len() != nv
        || b0 + nb > nv
        || a_terms.len() < (1 + nbra) * rows
        || y_terms.len() < (1 + nbra) * rows
        || w.len() < rows
        || delta.len() < batch.tuples()
        || dots.len() < dots_len(batch, nbra)
        || sums.len() < sums_len(nbra, nc, nv)
        || ![nc, nv, m, b0, nb, nbra].into_iter().all(fits)
    {
        return Err(Error::config(format!(
            "srsi terms: {batch:?} at {nbra} bras over y {}, ys {}, λ {}, ec {}, ev {}, a {}, \
             ȳ {}, w {}, Δ {}, dots {}, sums {}",
            y.len(),
            ys.len(),
            lambda.len(),
            ec.len(),
            ev.len(),
            a_terms.len(),
            y_terms.len(),
            w.len(),
            delta.len(),
            dots.len(),
            sums.len()
        )));
    }
    let (a_terms, y_terms) = (
        write_address(a_terms, gpu.stream()),
        write_address(y_terms, gpu.stream()),
    );
    let (w, delta) = (
        write_address(w, gpu.stream()),
        write_address(delta, gpu.stream()),
    );
    let (dots, sums) = (
        write_address(dots, gpu.stream()),
        write_address(sums, gpu.stream()),
    );
    let raw = gpu.stream().raw();
    // SAFETY: y holds the batch's direct and exchange rows, ys nbra bras'
    // rows, λ m doubles, ec and ev nc and nv, and a_terms, y_terms, w,
    // delta, dots and sums what the kernels write (each checked above);
    // every dimension fits an i32.
    let launch = || unsafe {
        fb_srsi_terms(
            raw,
            nb as i32,
            nv as i32,
            nc as i32,
            m as i32,
            b0 as i32,
            nbra as i32,
            y.as_ptr().on(gpu.stream()),
            ys.as_ptr().on(gpu.stream()),
            lambda.as_ptr().on(gpu.stream()),
            ev.as_ptr().on(gpu.stream()),
            ec.as_ptr().on(gpu.stream()),
            a_terms,
            y_terms,
            w,
            delta,
            dots,
            sums,
        )
    };
    launch_status("fb_srsi_terms", launch)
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
    let (partials, out) = (
        write_address(partials, gpu.stream()),
        write_address(out, gpu.stream()),
    );
    let raw = gpu.stream().raw();
    // SAFETY: y holds the batch's direct and exchange rows, λ m doubles,
    // ec and ev nc and nv, partials and out what the kernel writes (each
    // checked above); every dimension fits an i32.
    let launch = || unsafe {
        fb_srsi_finish(
            raw,
            nb as i32,
            nv as i32,
            nc as i32,
            m as i32,
            b0 as i32,
            y.as_ptr().on(gpu.stream()),
            lambda.as_ptr().on(gpu.stream()),
            ev.as_ptr().on(gpu.stream()),
            ec.as_ptr().on(gpu.stream()),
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
