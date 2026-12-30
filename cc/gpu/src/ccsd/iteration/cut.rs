//! The iteration's cut (`docs/ccsd.md`, "What it holds"): the three
//! phases cut from one grant beside the resident tensors ([`Cut`],
//! [`Phases`]), and the one layout of each GPU's scratch that a caller's
//! budget declares and its lease carves ([`Tenants`]).

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};

use crate::ccsd::OrbitalCounts;
use crate::ccsd::density::DensityPhase;
use crate::ccsd::dress::DressPhase;
use crate::ccsd::ladder::LadderPhase;
use crate::ccsd::residual::ResidualPhase;

/// The dimensions of a closed-shell DF-CCSD: `n_aux` aux functions and
/// the frozen, active occupied and virtual orbitals, each extent the
/// phases and the DIIS ring take within 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    /// `n_aux`, the aux functions.
    pub q: usize,
    /// The frozen occupied orbitals.
    pub f: usize,
    /// The active occupied orbitals.
    pub o: usize,
    /// The virtual orbitals.
    pub v: usize,
}

/// Sets the occupied block of the residual phase that the default grant
/// holds, `B̃_vv` resident, or every active occupied orbital where there are
/// fewer (`[ccsd] mem_per_gpu`, [`Cut::wide`]).
///
/// Blocks of one orbital were 58 % of tetracene's iteration, every orbital in
/// one block 33 % (`docs/measured/ccsd.md`, "Measured"); eight is a few tasks
/// on any molecule the page serves, and its bytes grow as `o v²` beside a
/// resident set that grows as `o² v²`.
pub const RESIDUAL_BLOCK: usize = 8;

/// Sets the aux batch of the density phase that the default grant holds, or
/// every aux row where there are fewer ([`Cut::density_grant`]).
///
/// A batch's contractions read the `o² v²` intermediates once whatever its
/// rows, two flops a row for each eight bytes read: a batch of one row is
/// bound by the memory, and 128 rows, 32 flops a byte, are past an A100's
/// fp64 ridge, about 13. A row is about `5 n_mo²` doubles of the phase's
/// scratch.
pub const DENSITY_BATCH: usize = 128;

/// Holds the three phases, cut from one grant, the same on every GPU, and
/// whether `B̃_vv` is held on every GPU beside them through the turn.
///
/// Where it is held, the dress phase writes it there and the ladder and
/// residual phases read it in place (`docs/ccsd.md`, "The phases").
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// The dress phase.
    pub dress: DressPhase,
    /// The ladder phase.
    pub ladder: LadderPhase,
    /// The residual phase.
    pub residual: ResidualPhase,
    /// Whether `B̃_vv` is held on every GPU through the turn.
    pub held: bool,
}

impl Phases {
    /// The doubles of the one scratch the three share: the largest's.
    #[must_use]
    pub fn scratch_len(&self) -> usize {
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
    #[must_use]
    pub fn extents(q: usize, (f, o, v): (usize, usize, usize)) -> Option<Self> {
        let n = f.checked_add(o)?.checked_add(v)?;
        let ov = o.checked_mul(v)?;
        let column = ov.checked_mul(ov)?.checked_add(ov)?;
        let slab = q.checked_mul(v)?.checked_mul(v)?;
        let fits = [q, n, column, slab, n.checked_mul(n)?]
            .iter()
            .all(|&e| i32::try_from(e).is_ok());
        (fits && q * o * v > 0).then_some(Self { q, f, o, v })
    }

    /// `o² v²`, the doubles' amplitudes.
    #[must_use]
    pub fn l2(&self) -> usize {
        let ov = self.o * self.v;
        ov * ov
    }

    /// `o² v² + o v`: the amplitude vector `[t2, t1]`, DIIS's column, and
    /// the residual's result.
    #[must_use]
    pub fn column(&self) -> usize {
        self.l2() + self.o * self.v
    }

    /// The doubles of F̃'s four blocks on the device: `F̃_ov`, `F̃_vo`,
    /// `F′_oo` and `F′_vv`.
    #[must_use]
    pub fn fock_len(&self) -> usize {
        2 * self.o * self.v + self.o * self.o + self.v * self.v
    }

    /// The doubles uploaded every turn, F̃'s blocks, `B̃_oo` and `B̃_vo`;
    /// then the start's, the orbital energies and `B_ov`, after them.
    #[must_use]
    pub fn up_lens(&self) -> (usize, usize) {
        let (q, o, v) = (self.q, self.o, self.v);
        let turn = self.fock_len() + q * o * o + q * v * o;
        (turn, turn + o + v + q * o * v)
    }

    /// `n_aux v²`, the doubles of `B̃_vv`.
    #[must_use]
    pub fn vv_len(&self) -> usize {
        self.q * self.v * self.v
    }

    /// The bytes of the resident `t2`, which the refusal names.
    #[must_use]
    pub fn t2_bytes(&self) -> u64 {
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
    #[must_use]
    pub fn least(&self) -> u64 {
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        let phases = (DressPhase::least_bytes(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
        ))
        .max(LadderPhase::least_bytes(q, o, v))
        .max(ResidualPhase::bytes(q, o, v, 1, 1));
        self.resident_bytes().saturating_add(phases as u64)
    }

    /// The limit an unset grant (`[ccsd] mem_per_gpu`) takes past 2 GiB: the least,
    /// or more where `B̃_vv` held beside the resident tensors with the
    /// residual phase's block of [`RESIDUAL_BLOCK`] occupied orbitals
    /// reading it in place, and the dress phase's least, take more. The
    /// ladder's least in place, a tile of `v²` and `2 o²` of slices, is
    /// under the residual block's `X`, `w o v²`. A function of the
    /// dimensions alone, never of the card (`docs/memory.md`, "Batched
    /// only").
    #[must_use]
    pub fn wide(&self) -> u64 {
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        let residual = ResidualPhase::bytes(q, o, v, o.min(RESIDUAL_BLOCK), 0);
        let phases = residual.max(DressPhase::least_bytes(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
        ));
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
    #[must_use]
    pub fn density_grant(&self) -> u64 {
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
    pub fn phases(&self, limit: u64) -> Result<Phases> {
        let grant = limit.saturating_sub(self.resident_bytes());
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (self.q, self.f, self.o, self.v);
        // B̃_vv at the 64-byte boundary the phases' scratch begins at.
        let vv = (8 * self.vv_len()).next_multiple_of(64);
        if let Some(rest) = grant.checked_sub(vv) {
            let held = (DressPhase::new(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
                rest,
            ))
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
            dress: DressPhase::new(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
                grant,
            )?,
            ladder: LadderPhase::new(q, o, v, grant)?,
            residual: ResidualPhase::new(q, o, v, grant)?,
            held: false,
        })
    }
}

/// Holds the layout of the step's scratch, one for `mem_budget`'s declaration
/// and the body's carving.
///
/// It covers on every GPU first, the resident tensors then the phases' one
/// scratch, `device_common` and `pinned_common` bytes; then on gpu0 alone,
/// beside the grant, the update's.
pub struct Tenants {
    /// Every device span, gpu0's beside the grant last.
    pub device: Layout,
    /// Every pinned span, gpu0's last.
    pub pinned: Layout,
    /// The device bytes every GPU holds, gpu0's update's not among them.
    pub device_common: usize,
    /// The pinned bytes every GPU holds.
    pub pinned_common: usize,
    /// The amplitude vector `[t2, t1]`.
    pub amps: Span<f64>,
    /// `u = 2 t2 − t2ᵀ`.
    pub u: Span<f64>,
    /// The undressed `(ia|jb)`, `[i, j, a, b]`.
    pub g: Span<f64>,
    /// F̃'s blocks, `B̃_oo`, `B̃_vo`, then the active orbital energies
    /// and `B_ov`, as [`Cut::up_lens`] orders them.
    pub up: Span<f64>,
    /// The residual phase's result.
    pub out: Span<f64>,
    /// `B̃_vv` held through the turn ([`Phases::held`]); empty otherwise.
    pub vv: Span<f64>,
    /// The phases' one scratch.
    pub phases: Span<f64>,
    /// gpu0's: the update's Ω.
    pub omega: Span<f64>,
    /// gpu0's: the extrapolation.
    pub star: Span<f64>,
    /// gpu0's: the DIIS ring's iterates.
    pub iterates: Span<f64>,
    /// gpu0's: the DIIS ring's residuals.
    pub residuals: Span<f64>,
    /// gpu0's: the DIIS ring's Gram matrix.
    pub gram: Span<f64>,
    /// gpu0's: the DIIS ring's coefficients.
    pub coefficients: Span<f64>,
    /// gpu0's: the turn's scalars, `E`, `‖Δt‖²`, `Φ_vv` and `Φ_oo`.
    pub scalars: Span<f64>,
    /// gpu0's: the DIIS ring's singular flag.
    pub singular: Span<i32>,
    /// Pinned on every GPU: `up`'s host end.
    pub h_up: Span<f64>,
    /// Pinned on every GPU: the amplitudes' (gpu0's download, another
    /// GPU's upload).
    pub h_amps: Span<f64>,
    /// Pinned on every GPU: the residual's result's.
    pub h_out: Span<f64>,
    /// Pinned on every GPU: the dress phase's staging.
    pub h_dress: Span<f64>,
    /// Pinned on every GPU: the ladder phase's staging.
    pub h_ladder: Span<f64>,
    /// Pinned on every GPU: the ladder phase's landing.
    pub h_landing: Span<f64>,
    /// Pinned on every GPU: the residual phase's staging.
    pub h_residual: Span<f64>,
    /// Pinned on gpu0: the scalars' host end.
    pub h_scalars: Span<f64>,
    /// Pinned on gpu0: the flag's host end.
    pub h_singular: Span<i32>,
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

/// The layout at `cut`, the phases `p` and a DIIS ring of `space`
/// pairs: what a caller's `mem_budget` declares and its body carves
/// ([`carve`](super::carve), [`carve_gpu0`](super::carve_gpu0)).
#[must_use]
pub fn tenants(cut: &Cut, p: &Phases, space: usize) -> Tenants {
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
