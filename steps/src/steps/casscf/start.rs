//! `[casscf] start = "input"`'s tenants and body
//! (`docs/step_files.md`, "The CASSCF's start"): `input`'s orbitals
//! carried into this run's overlap, or with `[casscf] earlier_input`
//! extrapolated over the last steps' ([`Extrapolation`]); and the first
//! CI's guess, `input`'s vectors, or from [`fit::TURNED_FROM`] points
//! Σ_j w_j c_j, which the solver orthonormalizes.

use std::path::Path;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::flow::Step;
use fb_core_gpu::turn_read;

use super::options::{CI, CasscfTable, ORBITALS, RECORD, dim};
use super::{CasscfOutput, CasscfStep, record};
use crate::bus::{MainBus, Shared};
use crate::steps::carry::{Carry, Extrapolation, fit};
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, check_file, read_file, read_file_in};

/// [`Table::check`](crate::registry::Table::check)'s refusals of `table`'s `earlier_input` beside
/// `input`'s files, over `n` AOs and `space`, at the table's line `at`:
/// more directories than a start takes, and in each a file missing or of
/// another frame, naming both runs' file.
pub(super) fn check_earlier(
    table: &CasscfTable,
    at: &str,
    input: &Path,
    (n, space): (usize, &Space),
) -> Status {
    let refused = |why: String| Error::config(format!("{at}: [casscf] earlier_input: {why}"));
    let points = 1 + table.earlier_input.len();
    if points > fit::POINTS_MOST {
        return Err(refused(format!(
            "{} directories, over the {} a start is extrapolated over beside input",
            points - 1,
            fit::POINTS_MOST - 1
        )));
    }
    let beside = |file: &'static str| {
        move |why: String| {
            refused(format!(
                "{why}, beside '{}': the two runs' frames differ",
                input.join(file).display()
            ))
        }
    };
    for earlier in &table.earlier_input {
        check_file(earlier, ORBITALS, &[n, n], beside(ORBITALS))?;
        if points >= fit::TURNED_FROM || earlier.join(CI).is_file() {
            check_file(earlier, CI, &[dim(space, None)?, table.nroots], beside(CI))?;
        }
        let over = (None, table.nroots);
        record::held(CasscfStep::TABLE, &earlier.join(RECORD), space, over)
            .map_err(|e| beside(RECORD)(e.message))?;
    }
    Ok(())
}

/// The start's tenants of gpu0's step scratch: a file's orbitals' and the
/// CI's host ends and device copies, the orbitals' carry, and with
/// `[casscf] earlier_input` the [`Earlier`] points'.
pub(super) struct StartSpans {
    c: Span<f64>,
    ci: Span<f64>,
    h_c: Span<f64>,
    h_ci: Span<f64>,
    carry: Carry,
    earlier: Option<Earlier>,
}

/// A file's orbitals in the space's order and their extrapolation; from
/// [`fit::TURNED_FROM`] points the CI's sum and the point's being read.
struct Earlier {
    ordered: Span<f64>,
    extrapolation: Extrapolation,
    vectors: Option<[Span<f64>; 2]>,
}

impl StartSpans {
    /// The tenants over `out`'s space and points, appended to the step's
    /// `device` and `pinned` layouts; `lwork` is syevd's work at an order
    /// on gpu0.
    ///
    /// # Errors
    /// `lwork`'s.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        n: usize,
        out: &CasscfOutput,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let block = out.dim() * out.nroots;
        let blocks = (n, out.space.n_core, out.space.n_act);
        let points = 1 + out.earlier.len();
        Ok(Self {
            c: device.span(n * n),
            ci: device.span(block),
            h_c: pinned.span(n * n),
            h_ci: pinned.span(block),
            carry: Carry::new((&mut *device, &mut *pinned), blocks, &mut lwork)?,
            earlier: match points {
                1 => None,
                _ => Some(Earlier {
                    ordered: device.span(n * n),
                    vectors: (points >= fit::TURNED_FROM)
                        .then(|| [pinned.span(block), pinned.span(block)]),
                    extrapolation: Extrapolation::new((device, pinned), blocks, points, lwork)?,
                }),
            },
        })
    }

    /// The start's orbitals into `out`'s C, from the orbitals' and the
    /// CI's `files` of `input` and of each earlier directory, in the
    /// overlap `s`; and the CI's guess, `dim × nroots`, where `input`'s
    /// record lets its CI be taken ([`record::carried`]). A file whose
    /// active orbitals are not the last step's in order and sign holds its
    /// CI over other determinants: the guess is then `input`'s alone.
    ///
    /// # Errors
    /// The record's refusal, a read's failure, [`Carry::run`]'s and
    /// [`Extrapolation::run`]'s.
    pub(super) fn run<'s, S: Step<MainBus> + Entry>(
        self,
        shared: &Shared,
        out: &mut CasscfOutput,
        gpu: &GpuResources,
        scratch: &'s Lease<'_>,
        s: &DeviceBuf<f64>,
        [orbitals, ci_file]: [&str; 2],
    ) -> Result<Option<DeviceScratch<'s, f64>>> {
        let (n, r, dim) = (shared.dims.n_ao, out.nroots, out.dim());
        let stream = gpu.stream();
        let carries_ci = record::carried::<S>(shared, out)?;
        let mut h_c = scratch.pinned(GPU0, self.h_c);
        read_file::<S>(shared, orbitals, &[n, n], &mut h_c)?;
        let mut c = scratch.device(GPU0, self.c);
        let mut h_c = Some(turn_read!(stream.upload(&mut c, h_c)?)?);
        let (space, earlier) = (&out.space, &out.earlier);
        space.rotate(stream, n, &c, &mut out.c)?;
        self.carry.run(gpu, scratch, s, &mut out.c)?;
        let mut vectors = None;
        if let Some(points) = self.earlier {
            let mut ordered = scratch.device(GPU0, points.ordered);
            // The last file's orbitals are in `c` already.
            let own = points.extrapolation.run(
                gpu,
                scratch,
                s,
                &mut ordered,
                &mut out.c,
                |j, ordered| {
                    if let Some(dir) = j.checked_sub(1).map(|j| &earlier[j])
                        && let Some(mut host) = h_c.take()
                    {
                        read_file_in(dir, orbitals, &[n, n], &mut host)?;
                        h_c = Some(turn_read!(stream.upload(&mut c, host)?)?);
                    }
                    space.rotate(stream, n, &c, ordered)
                },
            )?;
            if points.vectors.is_some() && !own {
                log::info!(
                    "{}: an earlier point's active orbitals are not the last step's in order and \
                     sign: the CI starts from input's alone",
                    S::NAME
                );
            }
            vectors = points.vectors.filter(|_| own);
        }
        if !carries_ci {
            return Ok(None);
        }
        let mut h_ci = scratch.pinned(GPU0, self.h_ci);
        read_file::<S>(shared, ci_file, &[dim, r], &mut h_ci)?;
        if let Some([sum, read]) = vectors {
            let (mut sum, mut read) = (scratch.pinned(GPU0, sum), scratch.pinned(GPU0, read));
            sum.fill(0.0);
            let mut weights = fit::weights(1 + earlier.len());
            if let Some(w) = weights.next() {
                fit::add_roots(&mut sum, w, &h_ci, &h_ci, r);
            }
            for (dir, w) in earlier.iter().zip(weights) {
                read_file_in(dir, ci_file, &[dim, r], &mut read)?;
                fit::add_roots(&mut sum, w, &read, &h_ci, r);
            }
            h_ci = sum;
        }
        let mut ci = scratch.device(GPU0, self.ci);
        // The copy is dropped: its host end is a tenant of the lease, and
        // what reads it is on the same stream.
        drop(stream.upload(&mut ci, h_ci)?);
        Ok(Some(ci))
    }
}
