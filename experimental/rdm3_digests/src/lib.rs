//! The harness the rdm3 acceleration prototypes run in (milestone 78):
//! inputs, today's `fb_ci::rdm` builds as the reference, [`compare`] and a
//! synced timer, on GPU 0. A prototype is a `src/bin/<lever>.rs` beside
//! `src/bin/baseline.rs`, its kernels a `kernels/<lever>.cu` (`build.rs`
//! compiles every one into `libfb_rdm3_digests.so`, which the binaries
//! link; declare its entry points in the bin with `unsafe extern "C"`), its
//! results a `<lever>.md`.
//!
//! # Using it
//!
//! ```ignore
//! use fb_rdm3_digests::{Card, compare, random_inputs, read_roots, reference, with_card};
//!
//! let inputs = random_inputs(12); // CAS(12,12), N_α = N_β = 6
//! with_card(inputs.n, |card: &Card| {
//!     // The reference: fb_ci's build at the steps' tile, outputs on the host.
//!     let want = reference::rdm3(card, &inputs.even, &inputs.eri, fb_rdm3_digests::RDM3_TILE_BYTES)?;
//!     // The prototype: inputs up, its kernels timed, outputs down.
//!     let c = card.upload(&inputs.even);
//!     let mut dm3 = card.zeros(inputs.n.pow(6));
//!     let ((), seconds) = card.timed(|| my_launch(card.gpu, &c, &mut dm3))?;
//!     let ok = compare("dm3", &card.download(&dm3), &want.outputs[0].1, 1e-12);
//!     println!("lever {seconds:.3} s, reference {:.3} s", want.seconds);
//!     Ok(())
//! })
//! ```
//!
//! - **The card**, [`with_card`]: a ledger on GPU 0, its BLAS guard, and
//!   the one string set of `n / 2` electrons over `n` orbitals on the
//!   device, used for both spins (N_α = N_β). [`Card`]'s `upload`,
//!   `download` and `zeros` move host vectors; `timed` is the timer.
//! - **Inputs**, [`random_inputs`] at CAS(n,n): unit CI vectors even and
//!   odd under the α↔β swap, an even ket, `(tu|vw)` with its eightfold
//!   symmetry, and bars on dm3, f3ca and f3ac, fixed per `n`; and
//!   [`read_roots`], the roots of a run's `casscf_ci.npy` (full layout,
//!   `fci.direct_spin1`'s, `[I_α, I_β]` row-major).
//! - **The reference**, [`reference`]: `rdm3`, `trans_rdm3`, `rdm3_adjoint`
//!   and `trans_rdm3_adjoint`, each one timed call at the steps' tile
//!   ([`RDM3_TILE_BYTES`] for the forward builds, [`ADJOINT_TILE_BYTES`]
//!   for the adjoints and the gradient path's `rdm3`), returning its named
//!   outputs on the host, its tiles, its scratch and its seconds.
//! - **[`compare`]**: `max |a − b| / max |b|` of one tensor, printed with
//!   its bar and checked against it.
//! - **Timing**: [`Card::timed`] is one call's synced host wall time (the
//!   stream drained before and after). Phases by kernel come from one
//!   `nsys` run of the binary (`baseline.md` has the command and the
//!   kernels each phase sums).
//!
//! Every GPU run on the shared card goes under the card's lock:
//! `bash -c '. devtools/lib.sh && with_gpu_card cuda <binary>'` from the
//! repository root.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its buffers on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources};
use std::path::Path;
use std::time::Instant;

/// The forward builds' tile, `fb-mcscf`'s `nevpt2::state` `RDM3_TILE_BYTES`
/// (private there): `rdm3`'s R, L2 and W, `2 n² + n⁴` doubles a
/// determinant, under 64 MiB; `trans_rdm3` takes the same scratch.
pub const RDM3_TILE_BYTES: usize = 64 << 20;

/// The adjoints' tile, `fb-mcscf`'s `nevpt2::adjoint` `TILE_BYTES` (private
/// there), 512 MiB: the share of a tile's width in `rdm3_adjoint`'s,
/// `trans_rdm3_adjoint`'s and the gradient path's `rdm3`'s scratch.
pub const ADJOINT_TILE_BYTES: usize = 1 << 29;

/// The doubles `len` gives at the widest tile of `n_det` determinants
/// whose share, `len(width) − len(0)`, is under `tile_bytes`, at least one
/// determinant and at most every one: `fb-mcscf`'s `nevpt2::adjoint::capped`
/// (and `state`'s `tile`, the same width) at a given cap.
pub fn tiled(n_det: usize, tile_bytes: usize, len: impl Fn(usize) -> usize) -> usize {
    let per = len(1) - len(0);
    let width = tile_bytes / size_of::<f64>() / per.max(1);
    len(width.clamp(1, n_det.max(1)))
}

/// `max |got − want| / max |want|`, printed as one line
/// `compare <name>: <err> (bar <bar>) ok|FAIL`; true when within `bar`.
/// A `want` of zeros divides by the smallest positive double.
///
/// # Panics
/// For tensors of different lengths.
pub fn compare(name: &str, got: &[f64], want: &[f64], bar: f64) -> bool {
    assert_eq!(got.len(), want.len(), "compare {name}: lengths differ");
    let top = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let off = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let err = off / top.max(f64::MIN_POSITIVE);
    let ok = err <= bar;
    println!(
        "compare {name}: {err:.3e} (bar {bar:.0e}, max |want| {top:.3e}) {}",
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

/// Uniform in [-1, 1): splitmix64, as `fb-ci`'s tests draw.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `x / |x|`.
fn normalized(mut x: Vec<f64>) -> Vec<f64> {
    let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    x.iter_mut().for_each(|a| *a /= norm);
    x
}

/// A CAS(n,n)'s random inputs, N_α = N_β = n / 2, fixed for each `n`.
/// Vectors are full-layout, `[I_α, I_β]` row-major over the one string
/// set; tensors are row-major in `fb_ci::rdm`'s layouts.
pub struct Inputs {
    /// Orbitals, and electrons.
    pub n: usize,
    /// `c + cᵀ`, normalized: even under the α↔β string swap.
    pub even: Vec<f64>,
    /// `c − cᵀ`, normalized: odd under the swap.
    pub odd: Vec<f64>,
    /// A second even vector, a transition's ket (the bra is [`Self::even`]).
    pub ket: Vec<f64>,
    /// `(tu|vw)`, `n⁴` chemists' order, with the eightfold symmetry.
    pub eri: Vec<f64>,
    /// Random bars in [-1, 1) on dm3, f3ca and f3ac, `n⁶` each.
    pub dm3_bar: Vec<f64>,
    /// See [`Self::dm3_bar`].
    pub f3ca_bar: Vec<f64>,
    /// See [`Self::dm3_bar`].
    pub f3ac_bar: Vec<f64>,
}

/// [`Inputs`] at CAS(n,n), `n` even.
///
/// # Panics
/// For an odd `n`.
pub fn random_inputs(n: usize) -> Inputs {
    assert!(n % 2 == 0, "CAS(n,n) with N_α = N_β needs an even n");
    let s = StringSet::new(n, n / 2).expect("a string set");
    let m = s.count();
    let mut state = 0x4204_0000 + n as u64;
    let mut draw = |len: usize| -> Vec<f64> { (0..len).map(|_| uniform(&mut state)).collect() };
    let swapped = |c: &[f64], sign: f64| -> Vec<f64> {
        normalized(
            (0..m * m)
                .map(|k| c[k] + sign * c[(k % m) * m + k / m])
                .collect(),
        )
    };
    let c = draw(m * m);
    let (even, odd) = (swapped(&c, 1.0), swapped(&c, -1.0));
    let ket = swapped(&draw(m * m), 1.0);
    let mut eri = vec![0.0; n.pow(4)];
    let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
    for t in 0..n {
        for u in 0..=t {
            for v in 0..n {
                for w in 0..=v {
                    if t * n + u < v * n + w {
                        continue;
                    }
                    let x = uniform(&mut state);
                    for (a, b) in [((t, u), (v, w)), ((v, w), (t, u))] {
                        for (p, q) in [a, (a.1, a.0)] {
                            for (r, s) in [b, (b.1, b.0)] {
                                eri[at(p, q, r, s)] = x;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut draw = |len: usize| -> Vec<f64> { (0..len).map(|_| uniform(&mut state)).collect() };
    let n6 = n.pow(6);
    Inputs {
        n,
        even,
        odd,
        ket,
        eri,
        dm3_bar: draw(n6),
        f3ca_bar: draw(n6),
        f3ac_bar: draw(n6),
    }
}

/// The roots of a run's `casscf_ci.npy` at CAS(n,n), N_α = N_β = n / 2,
/// each a full-layout vector: the file is `dim × nroots`, root r its
/// column r (`docs/step_files.md`).
///
/// # Errors
/// The file's read, or a first dimension other than the set's
/// determinants.
pub fn read_roots(path: &Path, n: usize) -> Result<Vec<Vec<f64>>> {
    let array = fb_io::npy::read_npy(path)?;
    let dim = StringSet::new(n, n / 2)?.count().pow(2);
    let (rows, roots) = match array.shape[..] {
        [rows] => (rows, 1),
        [rows, roots] => (rows, roots),
        _ => (0, 0),
    };
    if rows != dim {
        return Err(Error::config(format!(
            "{}: shape {:?}, and CAS({n},{n}) has {dim} determinants",
            path.display(),
            array.shape
        )));
    }
    // Fortran order: each root's column is contiguous.
    Ok(array
        .data
        .chunks(dim)
        .take(roots)
        .map(<[f64]>::to_vec)
        .collect())
}

/// What a prototype runs on: GPU 0's budget and BLAS guard, and the one
/// string set of CAS(n,n) on the device for both spins.
pub struct Card<'a> {
    /// GPU 0's resources, locked: its stream and BLAS.
    pub gpu: &'a GpuResources,
    /// The budget every buffer is charged to.
    pub budget: &'a Budget<'a>,
    /// The string set of `n / 2` electrons in `n` orbitals, on the host.
    pub set: &'a StringSet,
    /// Its device copy, the α and the β set alike.
    pub strings: &'a DeviceStringSet<'a>,
}

/// Runs `f` on GPU 0 over CAS(n,n)'s one string set, the libraries
/// checked first.
///
/// # Panics
/// A library that fails its load check, a ledger or string set that
/// cannot be made, or a failed upload: the harness cannot start.
pub fn with_card<R>(n: usize, f: impl FnOnce(&Card<'_>) -> R) -> R {
    fb_ci::check_library().expect("libfb_ci_kernels");
    fb_core_gpu::check_library().expect("libfb_core_kernels");
    let ledger = || {
        let caps = Caps::read(&[0], &[None], None, Backing::Real).expect("GPU 0's caps");
        Ledger::new(caps, Backing::Real, vec![0], false)
    };
    let set = StringSet::new(n, n / 2).expect("a string set");
    let mut layout = Layout::new();
    let span = layout.span(DeviceStringSet::staging_len(&set));
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["tables"], &[vec![]]).expect("the tables");
    let lease = tables.lease("tables");
    let work = ledger();
    let budget = work.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let mut strings = DeviceStringSet::new(lease.device(0, span), &set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
    drop(
        strings
            .upload(gpu.stream(), &set, staging)
            .and_then(|p| p.sync())
            .expect("the strings' upload"),
    );
    f(&Card {
        gpu: &gpu,
        budget: &budget,
        set: &set,
        strings: &strings,
    })
}

impl Card<'_> {
    /// The determinants, `count²`.
    pub fn n_det(&self) -> usize {
        self.set.count().pow(2)
    }

    /// `values` on the device, synced.
    ///
    /// # Panics
    /// A failed copy.
    pub fn upload(&self, values: &[f64]) -> DeviceBuf<f64> {
        let mut buf = self.budget.device::<f64>(0, values.len());
        let mut staged = self.budget.pinned::<f64>(0, values.len());
        staged.copy_from_slice(values);
        drop(
            self.gpu
                .stream()
                .upload(&mut buf, staged)
                .and_then(|p| p.sync())
                .expect("an upload"),
        );
        buf
    }

    /// `len` zeros on the device, synced.
    ///
    /// # Panics
    /// A failed fill.
    pub fn zeros(&self, len: usize) -> DeviceBuf<f64> {
        let mut buf = self.budget.device::<f64>(0, len.max(1));
        let stream = self.gpu.stream();
        stream
            .zero(&mut buf)
            .and_then(|()| stream.sync())
            .expect("a zero");
        buf
    }

    /// `d` on the host, after the stream drains.
    ///
    /// # Panics
    /// A failed copy.
    pub fn download(&self, d: &impl DeviceSlice<f64>) -> Vec<f64> {
        let host = self.budget.pinned::<f64>(0, d.len());
        self.gpu
            .stream()
            .download(host, d)
            .and_then(|p| p.sync())
            .expect("a download")
            .to_vec()
    }

    /// `call`'s result and its synced host wall time in seconds: the stream
    /// drained before the clock starts and after `call` returns.
    ///
    /// # Errors
    /// `call`'s, or a fault the drain surfaces.
    pub fn timed<R>(&self, call: impl FnOnce() -> Result<R>) -> Result<(R, f64)> {
        self.gpu.stream().sync()?;
        let start = Instant::now();
        let r = call()?;
        self.gpu.stream().sync()?;
        Ok((r, start.elapsed().as_secs_f64()))
    }
}

/// Today's builds, `fb_ci::rdm`'s, at the steps' tiles: each uploads its
/// inputs, times one call ([`Card::timed`]) and downloads its outputs.
pub mod reference {
    use super::{ADJOINT_TILE_BYTES, Card, RDM3_TILE_BYTES, tiled};
    use fb_ci::rdm;
    use fb_core::error_handling::Result;
    use fb_core_gpu::device::{DeviceSlice, part};

    /// One call: its outputs on the host by name, in the build's order,
    /// its tiles, its scratch in doubles (what `rdm3_counts` and
    /// `trans_rdm3_counts` take) and its synced wall time.
    pub struct Run {
        /// `(name, tensor)`, row-major in the build's layout.
        pub outputs: Vec<(&'static str, Vec<f64>)>,
        /// The build's return value.
        pub tiles: usize,
        /// The scratch it was given, doubles.
        pub scratch: usize,
        /// [`Card::timed`]'s seconds.
        pub seconds: f64,
    }

    /// `fb_ci::rdm::rdm3` of `vector` with `eri`: dm3, f3ca, f3ac, at a
    /// tile under `tile_bytes` ([`RDM3_TILE_BYTES`], the energy's, or
    /// [`ADJOINT_TILE_BYTES`], the gradient path's).
    ///
    /// # Errors
    /// The build's.
    pub fn rdm3(card: &Card<'_>, vector: &[f64], eri: &[f64], tile_bytes: usize) -> Result<Run> {
        let n = card.set.n_orbitals();
        let len = tiled(card.n_det(), tile_bytes, |w| {
            rdm::rdm3_scratch_len(n, card.n_det(), w, rdm::Parity::None)
        });
        let (c, e) = (card.upload(vector), card.upload(eri));
        let mut out = [0; 3].map(|_| card.zeros(n.pow(6)));
        let mut scratch = card.zeros(len);
        let [dm3, f3ca, f3ac] = &mut out;
        let s = (card.strings, card.strings);
        let (tiles, seconds) = card.timed(|| {
            rdm::rdm3(
                card.gpu,
                s,
                (&c, rdm::Parity::None),
                &e,
                dm3,
                f3ca,
                f3ac,
                &mut scratch,
            )
        })?;
        let [dm3, f3ca, f3ac] = out.map(|o| card.download(&o));
        Ok(Run {
            outputs: vec![("dm3", dm3), ("f3ca", f3ca), ("f3ac", f3ac)],
            tiles,
            scratch: len,
            seconds,
        })
    }

    /// `fb_ci::rdm::trans_rdm3` between `bra` and `ket`: dm1, dm2, dm3, in
    /// [`rdm3`]'s scratch at [`RDM3_TILE_BYTES`], as `nevpt2::state` gives it.
    ///
    /// # Errors
    /// The build's.
    pub fn trans_rdm3(card: &Card<'_>, bra: &[f64], ket: &[f64]) -> Result<Run> {
        let n = card.set.n_orbitals();
        let len = tiled(card.n_det(), RDM3_TILE_BYTES, |w| {
            rdm::rdm3_scratch_len(n, card.n_det(), w, rdm::Parity::None)
        });
        let (b, k) = (card.upload(bra), card.upload(ket));
        let mut out = [2, 4, 6].map(|p| card.zeros(n.pow(p)));
        let mut scratch = card.zeros(len);
        let [dm1, dm2, dm3] = &mut out;
        let s = (card.strings, card.strings);
        let (tiles, seconds) = card.timed(|| {
            rdm::trans_rdm3(
                card.gpu,
                s,
                (&b, &k),
                (rdm::Parity::None, rdm::Parity::None),
                (dm1, dm2, dm3),
                &mut scratch,
            )
        })?;
        let [dm1, dm2, dm3] = out.map(|o| card.download(&o));
        Ok(Run {
            outputs: vec![("dm1", dm1), ("dm2", dm2), ("dm3", dm3)],
            tiles,
            scratch: len,
            seconds,
        })
    }

    /// `fb_ci::rdm::rdm3_adjoint` of `vector` with `eri` under the bars
    /// `(dm3, f3ca, f3ac)`: vector_bar, eri_bar, at [`ADJOINT_TILE_BYTES`].
    ///
    /// # Errors
    /// The build's.
    pub fn rdm3_adjoint(
        card: &Card<'_>,
        vector: &[f64],
        eri: &[f64],
        (dm3_bar, f3ca_bar, f3ac_bar): (&[f64], &[f64], &[f64]),
    ) -> Result<Run> {
        let n = card.set.n_orbitals();
        let len = tiled(card.n_det(), ADJOINT_TILE_BYTES, |w| {
            rdm::rdm3_adjoint_scratch_len(n, card.n_det(), w, rdm::Parity::None, true)
        });
        let (c, e) = (card.upload(vector), card.upload(eri));
        let bars = [dm3_bar, f3ca_bar, f3ac_bar].map(|b| card.upload(b));
        let (mut c_bar, mut e_bar) = (card.zeros(vector.len()), card.zeros(eri.len()));
        let mut scratch = card.zeros(len);
        let s = (card.strings, card.strings);
        let f3 = Some((
            part(&bars[1], 0, bars[1].len()),
            part(&bars[2], 0, bars[2].len()),
            None,
        ));
        let (tiles, seconds) = card.timed(|| {
            rdm::rdm3_adjoint(
                card.gpu,
                s,
                (&c, rdm::Parity::None),
                &e,
                &bars[0],
                f3,
                &mut c_bar,
                &mut e_bar,
                &mut scratch,
            )
        })?;
        Ok(Run {
            outputs: vec![
                ("vector_bar", card.download(&c_bar)),
                ("eri_bar", card.download(&e_bar)),
            ],
            tiles,
            scratch: len,
            seconds,
        })
    }

    /// `fb_ci::rdm::trans_rdm3_adjoint` between `bra` and `ket` under
    /// `dm3_bar`: bra_bar, ket_bar, at [`ADJOINT_TILE_BYTES`].
    ///
    /// # Errors
    /// The build's.
    pub fn trans_rdm3_adjoint(
        card: &Card<'_>,
        bra: &[f64],
        ket: &[f64],
        dm3_bar: &[f64],
    ) -> Result<Run> {
        let n = card.set.n_orbitals();
        let len = tiled(card.n_det(), ADJOINT_TILE_BYTES, |w| {
            rdm::rdm3_adjoint_scratch_len(n, card.n_det(), w, rdm::Parity::None, false)
        });
        let (b, k, bar) = (card.upload(bra), card.upload(ket), card.upload(dm3_bar));
        let (mut b_bar, mut k_bar) = (card.zeros(bra.len()), card.zeros(ket.len()));
        let mut scratch = card.zeros(len);
        let s = (card.strings, card.strings);
        let (tiles, seconds) = card.timed(|| {
            rdm::trans_rdm3_adjoint(
                card.gpu,
                s,
                (&b, &k),
                (rdm::Parity::None, rdm::Parity::None),
                &bar,
                (&mut b_bar, &mut k_bar),
                &mut scratch,
            )
        })?;
        Ok(Run {
            outputs: vec![
                ("bra_bar", card.download(&b_bar)),
                ("ket_bar", card.download(&k_bar)),
            ],
            tiles,
            scratch: len,
            seconds,
        })
    }
}
