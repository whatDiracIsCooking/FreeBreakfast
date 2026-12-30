//! `nevpt2_response`'s Λ ([`Lambda`]), a buffer a seed, a state's or
//! h_PQ's, its leading orbital rows resident on gpu0 under two ranked
//! claims ([`claim`], `docs/memory.md`, "Batched only"), and its two files
//! ([`files::LAMBDA`](super::files::LAMBDA)), each its seeds' runs in
//! order ([`Lambda::runs`]), which the generic write and load walk.

use fb_core_gpu::budget::{Budget, Claim, DeviceBuf, HeapResident, Rank, Resident};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_mrpt::integrals::LambdaRows;

use super::Nevpt2ResponseOutput;
use crate::bus::Shared;
use crate::files::{Run, RunMut, Runs};
use crate::steps::GPU0;
use crate::steps::cubic::Cubic;
use crate::steps::densities::Scf;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::cubic::skeleton::Nevpt2CubicSkeletonStep;

/// One seed's Λ, `n_aux n_mo²` in B's `[p][q][Q]`, by its orbital rows
/// p, a row `n_mo n_aux` doubles: its leading rows on gpu0 in up to two
/// pieces, the [`Rank::LambdaCore`] claim's then the
/// [`Rank::LambdaRest`] claim's, and the rest on the host, whose buffer
/// keeps Λ's length and offsets ([`Resident::Direct`]).
pub(crate) struct Lambda {
    host: HeapResident<f64>,
    device: [Option<DeviceBuf<f64>>; 2],
    row: usize,
}

impl Lambda {
    /// A seed's Λ over `m` orbitals and `q` aux functions, declared on
    /// `budget`; its device rows are [`place`]'s.
    pub(super) fn budget(budget: &Budget<'_>, (q, m): (usize, usize)) -> Lambda {
        Lambda {
            host: budget.heap_resident(q * m * m, Resident::Direct),
            device: [None, None],
            row: q * m,
        }
    }

    /// Λ to write (the seam the walks and Lagrangians take it through).
    pub(super) fn rows(&mut self) -> LambdaRows<'_> {
        let [d0, d1] = &mut self.device;
        LambdaRows::new(
            [d0.as_mut().map(whole_mut), d1.as_mut().map(whole_mut)],
            &mut self.host,
            self.row,
        )
    }

    /// Λ to read, as `MoAdjoint::lambda` takes it: each device piece,
    /// then the host rows past them.
    pub(crate) fn read(&self) -> ([Option<Part<'_, f64>>; 2], &[f64]) {
        let [d0, d1] = &self.device;
        let at = self.on_device() * self.row;
        (
            [d0.as_ref().map(whole), d1.as_ref().map(whole)],
            &self.host[at.min(self.host.len())..],
        )
    }

    /// Λ as its file holds it: each device piece, then the host rows.
    pub(super) fn runs(&self) -> impl Iterator<Item = Run<'_>> {
        let (pieces, host) = self.read();
        (pieces.into_iter().flatten().map(Run::Device)).chain([Run::Host(host)])
    }

    /// [`Lambda::runs`], to load.
    pub(super) fn runs_mut(&mut self) -> impl Iterator<Item = RunMut<'_>> {
        let at = (self.on_device() * self.row).min(self.host.len());
        let [d0, d1] = &mut self.device;
        let pieces = [d0.as_mut().map(whole_mut), d1.as_mut().map(whole_mut)];
        (pieces.into_iter().flatten().map(RunMut::Device))
            .chain([RunMut::Host(&mut self.host[at..])])
    }

    /// The rows on gpu0.
    fn on_device(&self) -> usize {
        (self.device.iter().flatten())
            .map(DeviceSlice::len)
            .sum::<usize>()
            / self.row.max(1)
    }
}

/// The states' Λ file's runs, each state's in turn.
pub(super) const STATES: Runs<Nevpt2ResponseOutput> = (
    |out| out.lambda.iter().flat_map(Lambda::runs).collect(),
    |out| out.lambda.iter_mut().flat_map(Lambda::runs_mut).collect(),
);

/// The whole of a device piece, to write.
fn whole_mut(d: &mut DeviceBuf<f64>) -> PartMut<'_, f64> {
    let len = d.len();
    part_mut(d, 0, len)
}

/// The whole of a device piece, to read.
fn whole(d: &DeviceBuf<f64>) -> Part<'_, f64> {
    part(d, 0, d.len())
}

/// The two claims on gpu0 of Λ's rows at `seeds` seeds of `(q, m)` with
/// `core` core orbitals, frozen ones among them, a unit an orbital row at
/// every seed: [`Rank::LambdaCore`], rows `[0, core)`, the walks' drains'
/// rows, and [`Rank::LambdaRest`], the rest, which the orbital source
/// reads. None beside `[hessian]`, `[cubic]` or the cubic's skeleton's
/// table, whose readers take Λ on the host, as B's claims hold none
/// under `[eri] write` or `load` (`docs/memory.md`, "One declaration of
/// resident rows").
pub(super) fn claim(
    shared: &Shared,
    budget: &Budget<'_>,
    (seeds, core, (q, m)): (usize, usize, (usize, usize)),
) -> [Claim; 2] {
    let rows = if on_host(shared, seeds) {
        0
    } else {
        rows_cap(m)
    };
    let unit = (seeds * q * m * 8, q * m);
    let (core, rest) = (
        core.min(rows),
        rows.saturating_sub(core).min(m - core.min(m)),
    );
    #[expect(clippy::disallowed_macros, reason = "a unit a row, in mem_budget")]
    [
        budget.claim(GPU0, Rank::LambdaCore, 0, vec![unit; core]),
        budget.claim(GPU0, Rank::LambdaRest, core * q * m, vec![unit; rest]),
    ]
}

/// Whether the step's claims ask for nothing at `seeds` seeds: beside
/// `[hessian]`, `[cubic]` or the cubic's skeleton's table, or with no
/// seed; `DfGradient<Casscf>`'s stores' claim asks for none there too.
pub(crate) fn on_host(shared: &Shared, seeds: usize) -> bool {
    let config = &shared.config;
    config.written::<Hessian<Scf>>()
        || config.written::<Cubic<Scf>>()
        || config.written::<Nevpt2CubicSkeletonStep>()
        || seeds == 0
}

/// The rows of Λ the claims ask for, `m`; a test build's `LAMBDA_ROWS`
/// where set.
fn rows_cap(m: usize) -> usize {
    #[cfg(feature = "test-support")]
    {
        let cap = LAMBDA_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        if cap != usize::MAX {
            return cap.min(m);
        }
    }
    m
}

/// Sets the rows of Λ that `nevpt2_response`'s two claims ask for, for the
/// crate's own tests alone (feature `test-support`).
///
/// The values are `usize::MAX`, the default, every row; 0 none, Λ all on the
/// host; the core rows alone, the [`Rank::LambdaCore`] claim's. Without the
/// feature it does not exist and the claims ask for every row.
#[cfg(feature = "test-support")]
pub static LAMBDA_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The claims' granted memory carved into `out`'s seeds, the states' in
/// order then h_PQ's, each claim's buffer a run a seed of its granted
/// rows; once, the first compute or load, before the generic load.
pub(super) fn place(out: &mut Nevpt2ResponseOutput) {
    let Some(mut claims) = out.claims.take() else {
        return;
    };
    let coupling = out.coupling.as_mut().map(|k| &mut k.h_pq.lambda);
    let mut seeds: Vec<&mut Lambda> = out.lambda.iter_mut().chain(coupling).collect();
    for (j, claim) in claims.iter_mut().enumerate() {
        let rows = claim.units();
        let Some(mut buf) = claim.take() else {
            continue;
        };
        for seed in &mut seeds {
            let (mine, rest) = buf.split_at::<f64, u8>(rows * seed.row * 8);
            seed.device[j] = Some(mine);
            buf = rest;
        }
    }
}
