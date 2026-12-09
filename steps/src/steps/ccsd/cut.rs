//! The `ccsd` step's cut (`docs/ccsd.md`, "What it holds"): the three
//! phases cut from `[ccsd] mem_per_gpu` beside the resident tensors
//! ([`Cut`], [`Phases`]), and the one layout of each GPU's scratch that
//! `mem_budget` declares and the body carves ([`Tenants`]).

use fb_cc::ccsd::density::DensityPhase;
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::flow::Step;

use super::CcsdStep;
use crate::bus::Shared;

/// The dimensions of a closed-shell DF-CCSD: `n_aux` aux functions and
/// the frozen, active occupied and virtual orbitals, each extent the
/// phases and the DIIS ring take within 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cut {
    pub(crate) q: usize,
    pub(crate) f: usize,
    pub(crate) o: usize,
    pub(crate) v: usize,
}

/// The residual phase's occupied block the default grant holds, `B̃_vv`
/// resident, or every active occupied orbital where there are fewer
/// (`[ccsd] mem_per_gpu`, [`Cut::wide`]). Blocks of one orbital were 58 %
/// of tetracene's iteration, every orbital in one block 33 % (`docs/ccsd.md`,
/// "Measured"); eight is a few tasks on any molecule the page serves, and
/// its bytes grow as `o v²` beside a resident set that grows as `o² v²`.
pub(crate) const RESIDUAL_BLOCK: usize = 8;

/// The density phase's aux batch the default grant holds, or every aux row
/// where there are fewer ([`Cut::density_grant`]). A batch's contractions
/// read the `o² v²` intermediates once whatever its rows, two flops a row
/// for each eight bytes read: a batch of one row is bound by the memory,
/// and 128 rows, 32 flops a byte, are past an A100's fp64 ridge, about 13.
/// A row is about `5 n_mo²` doubles of the phase's scratch.
pub(crate) const DENSITY_BATCH: usize = 128;

/// The three phases, cut from one grant, the same on every GPU, and
/// whether `B̃_vv` is held on every GPU beside them through the turn: the
/// dress phase writes it there and the ladder and residual phases read it
/// in place (`docs/ccsd.md`, "The phases").
#[derive(Clone, Copy, Debug)]
pub(crate) struct Phases {
    pub(crate) dress: DressPhase,
    pub(crate) ladder: LadderPhase,
    pub(crate) residual: ResidualPhase,
    pub(crate) held: bool,
}

impl Phases {
    /// The doubles of the one scratch the three share: the largest's.
    pub(crate) fn scratch_len(&self) -> usize {
        (self.dress.device_len())
            .max(self.ladder.device_len())
            .max(self.residual.device_len())
    }
}

impl Cut {
    /// The cut at `q` aux functions and `(f, o, v)` orbitals: `None` past
    /// the 32-bit extents of the phases' gemms and of the DIIS ring's
    /// column, `o v + o² v²`, or with no aux function, active occupied or
    /// virtual orbital.
    pub(crate) fn extents(q: usize, (f, o, v): (usize, usize, usize)) -> Option<Cut> {
        let n = f.checked_add(o)?.checked_add(v)?;
        let ov = o.checked_mul(v)?;
        let column = ov.checked_mul(ov)?.checked_add(ov)?;
        let slab = q.checked_mul(v)?.checked_mul(v)?;
        let fits = [q, n, column, slab, n.checked_mul(n)?]
            .iter()
            .all(|&e| i32::try_from(e).is_ok());
        (fits && q * o * v > 0).then_some(Cut { q, f, o, v })
    }

    /// `o² v²`, the doubles' amplitudes.
    pub(crate) fn l2(&self) -> usize {
        let ov = self.o * self.v;
        ov * ov
    }

    /// `o² v² + o v`: the amplitude vector `[t2, t1]`, DIIS's column, and
    /// the residual's result.
    pub(crate) fn column(&self) -> usize {
        self.l2() + self.o * self.v
    }

    /// The doubles of F̃'s four blocks on the device: `F̃_ov`, `F̃_vo`,
    /// `F′_oo` and `F′_vv`.
    pub(crate) fn fock_len(&self) -> usize {
        2 * self.o * self.v + self.o * self.o + self.v * self.v
    }

    /// The doubles uploaded every turn, F̃'s blocks, `B̃_oo` and `B̃_vo`;
    /// then the start's, the orbital energies and `B_ov`, after them.
    pub(crate) fn up_lens(&self) -> (usize, usize) {
        let (q, o, v) = (self.q, self.o, self.v);
        let turn = self.fock_len() + q * o * o + q * v * o;
        (turn, turn + o + v + q * o * v)
    }

    /// `n_aux v²`, the doubles of `B̃_vv`.
    pub(crate) fn vv_len(&self) -> usize {
        self.q * self.v * self.v
    }

    /// The bytes of the resident `t2`, which the refusal names.
    pub(crate) fn t2_bytes(&self) -> u64 {
        8 * self.l2() as u64
    }

    /// The resident tensors' bytes on each GPU, at the 64-byte boundary
    /// the phases' scratch begins at ([`Tenants`]).
    fn resident_bytes(&self) -> u64 {
        let mut l = Layout::new();
        let _ = resident(self, &mut l);
        l.bytes().next_multiple_of(64) as u64
    }

    /// The fewest bytes of each GPU the step runs at: the resident
    /// tensors beside the largest of the phases' leasts.
    pub(crate) fn least(&self) -> u64 {
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        let phases = (DressPhase::least_bytes(q, (f, o, v)))
            .max(LadderPhase::least_bytes(q, o, v))
            .max(ResidualPhase::bytes(q, o, v, 1, 1));
        self.resident_bytes().saturating_add(phases as u64)
    }

    /// The limit an unset `[ccsd] mem_per_gpu` takes past 2 GiB: the least,
    /// or more where `B̃_vv` held beside the resident tensors with the
    /// residual phase's block of [`RESIDUAL_BLOCK`] occupied orbitals
    /// reading it in place, and the dress phase's least, take more. The
    /// ladder's least in place, a tile of `v²` and `2 o²` of slices, is
    /// under the residual block's `X`, `w o v²`. A function of the
    /// dimensions alone, never of the card (`docs/memory.md`, "Batched
    /// only").
    pub(crate) fn wide(&self) -> u64 {
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        let residual = ResidualPhase::bytes(q, o, v, o.min(RESIDUAL_BLOCK), 0);
        let phases = residual.max(DressPhase::least_bytes(q, (f, o, v)));
        let held = (8 * self.vv_len())
            .next_multiple_of(64)
            .saturating_add(phases);
        (self.least()).max(self.resident_bytes().saturating_add(held as u64))
    }

    /// The fewest bytes of scratch the density phase batches
    /// [`DENSITY_BATCH`] aux rows at, every row where there are fewer, at
    /// or past its least: the step that runs it defaults to them beside its
    /// resident tensors. The phase's batch is the widest that fits its
    /// grant, so the bytes are found by bisection over its own cut.
    pub(crate) fn density_grant(&self) -> u64 {
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        let batch = q.min(DENSITY_BATCH);
        let holds = |bytes: usize| {
            DensityPhase::new(q, f, o, v, bytes).is_ok_and(|phase| phase.batch() >= batch)
        };
        let least = DensityPhase::least_bytes(q, f, o, v);
        if holds(least) {
            return least as u64;
        }
        let (mut lo, mut hi) = (least, least.saturating_mul(2));
        while !holds(hi) {
            if hi == usize::MAX {
                return least as u64;
            }
            (lo, hi) = (hi, hi.saturating_mul(2));
        }
        // `lo` does not hold and `hi` does.
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if holds(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi as u64
    }

    /// The three phases within `limit` bytes of each GPU, beside the
    /// resident tensors: `B̃_vv` held beside them and the ladder and
    /// residual phases cut in place where the rest of the grant holds
    /// every phase's least, and otherwise each phase cut from the whole
    /// grant, `B̃_vv` up from its host slab.
    ///
    /// # Errors
    /// A phase's refusal of a grant under its least, which the table's
    /// check refuses first.
    pub(crate) fn phases(&self, limit: u64) -> Result<Phases> {
        let grant = limit.saturating_sub(self.resident_bytes());
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        // B̃_vv at the 64-byte boundary the phases' scratch begins at.
        let vv = (8 * self.vv_len()).next_multiple_of(64);
        if let Some(rest) = grant.checked_sub(vv) {
            let held = (DressPhase::new(q, (f, o, v), rest))
                .and_then(|dress| Ok((dress, LadderPhase::in_place(q, o, v, rest)?)))
                .and_then(|(dress, ladder)| {
                    let residual = ResidualPhase::in_place(q, o, v, rest)?;
                    Ok(Phases {
                        dress,
                        ladder,
                        residual,
                        held: true,
                    })
                });
            if let Ok(held) = held {
                return Ok(held);
            }
        }
        Ok(Phases {
            dress: DressPhase::new(q, (f, o, v), grant)?,
            ladder: LadderPhase::new(q, o, v, grant)?,
            residual: ResidualPhase::new(q, o, v, grant)?,
            held: false,
        })
    }
}

/// The step's scratch, one layout for `mem_budget`'s declaration and the
/// body's carving: on every GPU first, the resident tensors then the
/// phases' one scratch, `device_common` and `pinned_common` bytes; then
/// on gpu0 alone, beside the grant, the update's.
pub(crate) struct Tenants {
    pub(crate) device: Layout,
    pub(crate) pinned: Layout,
    pub(crate) device_common: usize,
    pub(crate) pinned_common: usize,
    /// The amplitude vector `[t2, t1]`.
    pub(crate) amps: Span<f64>,
    pub(crate) u: Span<f64>,
    /// The undressed `(ia|jb)`, `[i, j, a, b]`.
    pub(crate) g: Span<f64>,
    /// F̃'s blocks, `B̃_oo`, `B̃_vo`, then the active orbital energies
    /// and `B_ov`, as [`Cut::up_lens`] orders them.
    pub(crate) up: Span<f64>,
    /// The residual phase's result.
    pub(crate) out: Span<f64>,
    /// `B̃_vv` held through the turn ([`Phases::held`]); empty otherwise.
    pub(crate) vv: Span<f64>,
    pub(crate) phases: Span<f64>,
    /// gpu0's: the update's Ω, the extrapolation, the ring's iterates and
    /// residuals, its Gram and coefficients, and the turn's scalars, `E`,
    /// `‖Δt‖²`, `Φ_vv` and `Φ_oo`; and the ring's flag.
    pub(crate) omega: Span<f64>,
    pub(crate) star: Span<f64>,
    pub(crate) iterates: Span<f64>,
    pub(crate) residuals: Span<f64>,
    pub(crate) gram: Span<f64>,
    pub(crate) coefficients: Span<f64>,
    pub(crate) scalars: Span<f64>,
    pub(crate) singular: Span<i32>,
    /// Pinned on every GPU: `up`'s host end, the amplitudes' (gpu0's
    /// download, another GPU's upload), the residual's result's, and the
    /// phases' staging and landing.
    pub(crate) h_up: Span<f64>,
    pub(crate) h_amps: Span<f64>,
    pub(crate) h_out: Span<f64>,
    pub(crate) h_dress: Span<f64>,
    pub(crate) h_ladder: Span<f64>,
    pub(crate) h_landing: Span<f64>,
    pub(crate) h_residual: Span<f64>,
    /// Pinned on gpu0: the scalars' and the flag's host ends.
    pub(crate) h_scalars: Span<f64>,
    pub(crate) h_singular: Span<i32>,
}

/// The resident spans, in [`Tenants`]' order, into `l`.
fn resident(cut: &Cut, l: &mut Layout) -> [Span<f64>; 5] {
    let column = cut.column();
    [
        l.span(column),
        l.span(cut.l2()),
        l.span(cut.l2()),
        l.span(cut.up_lens().1),
        l.span(column),
    ]
}

/// The scalars gpu0 reads each turn: `E`, `‖Δt‖²`, `Φ_vv` and `Φ_oo`.
pub(crate) fn scalars_len(cut: &Cut) -> usize {
    2 + cut.v * cut.v + cut.o * cut.o
}

/// The layout at `cut`, the phases `p` and a ring of `space` pairs.
pub(crate) fn tenants(cut: &Cut, p: &Phases, space: usize) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let [amps, u, g, up, out] = resident(cut, &mut device);
    let vv = device.span(if p.held { cut.vv_len() } else { 0 });
    let phases = device.span(p.scratch_len());
    let device_common = device.bytes();
    let column = cut.column();
    let h_up = pinned.span(cut.up_lens().1);
    let h_amps = pinned.span(column);
    let h_out = pinned.span(column);
    let h_dress = pinned.span(p.dress.staging_len());
    let h_ladder = pinned.span(p.ladder.staging_len());
    let h_landing = pinned.span(p.ladder.landing_len());
    let h_residual = pinned.span(p.residual.staging_len());
    let pinned_common = pinned.bytes();
    Tenants {
        amps,
        u,
        g,
        up,
        out,
        vv,
        phases,
        omega: device.span(column),
        star: device.span(column),
        iterates: device.span(space * column),
        residuals: device.span(space * column),
        gram: device.span(space * space),
        coefficients: device.span(space),
        scalars: device.span(scalars_len(cut)),
        singular: device.span(1),
        h_up,
        h_amps,
        h_out,
        h_dress,
        h_ladder,
        h_landing,
        h_residual,
        h_scalars: pinned.span(scalars_len(cut)),
        h_singular: pinned.span(1),
        device_common,
        pinned_common,
        device,
        pinned,
    }
}

/// The context [`crate::run`] puts on a device cap's refusal of a plan
/// under `[ccsd]`: gpu0's bytes beside the grant, the DIIS ring of
/// `[ccsd] diis_space` pairs the most of them, so a smaller `diis_space`
/// or `mem_per_gpu` lowers gpu0's. `None` with no `[ccsd]`.
pub(crate) fn beside_the_grant(shared: &Shared) -> Option<String> {
    if !shared.config.written::<CcsdStep>() {
        return None;
    }
    let options = shared.options::<CcsdStep>();
    let cut = cut_of(shared).ok()?;
    let phases = cut.phases(options.grant(cut.wide())).ok()?;
    let t = tenants(&cut, &phases, options.diis_space);
    let ring = 8 * (2 * options.diis_space * cut.column());
    Some(format!(
        "[ccsd] diis_space = {}: gpu0 holds the DIIS ring's {ring} bytes, of {} beside the \
         grant of [ccsd] mem_per_gpu; a smaller diis_space or mem_per_gpu lowers gpu0's",
        options.diis_space,
        t.device.bytes() - t.device_common
    ))
}

/// The cut at `shared`: the frozen, active and virtual orbitals of
/// `[ccsd]` over the SCF's fit.
///
/// # Errors
/// `Unsupported` past the 32-bit extents, which setup refuses first.
pub(crate) fn cut_of(shared: &Shared) -> Result<Cut> {
    let dims = &shared.dims;
    let f = shared.options::<CcsdStep>().frozen(dims);
    let (o, v) = (
        dims.n_beta.saturating_sub(f),
        dims.n_ao.saturating_sub(dims.n_beta),
    );
    Cut::extents(dims.eri.n_aux, (f, o, v)).ok_or_else(|| {
        Error::unsupported(format!(
            "the {} step's {o} active occupied and {v} virtual orbitals over {} aux functions \
             are past its 32-bit extents",
            CcsdStep::NAME,
            dims.eri.n_aux
        ))
    })
}
