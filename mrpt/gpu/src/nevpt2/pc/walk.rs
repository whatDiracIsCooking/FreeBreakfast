//! Runs one class's walk of a state: its intermediates, its solve, and a pass of its slabs a bra.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut, part, split_at_mut};
use fb_core_gpu::scope;

use crate::class::{Class, n1, sizes, tuples};
use crate::class_solve::{
    Amplitudes, ClassEnergy, Ket, Modes, Pass, Poles, Sides, Spans, Totals, Walk, answer,
    intermediate, make_all, matrices, transition_matrices, u_at,
};
use crate::inputs::EnergyInputs;
use crate::integrals::BlockSource;
use crate::intermediates::Intermediate;

/// What a class's walk is entered with beside its class, its blocks and its step.
pub(super) struct Entry<'e> {
    /// The floor of a state's own cut.
    pub(super) floor: f64,
    /// Where a state's own U is read; none is the heap.
    pub(super) span: Option<&'e mut [f64]>,
    /// The bras a state's own walk couples, one pass each.
    pub(super) bras: &'e [&'e EnergyInputs<'e>],
    /// What takes the state's amplitudes.
    pub(super) amplitudes: Amplitudes<'e>,
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// The class of a state: its intermediates, its solve, then its walk
    /// and its poles; beside it the poles' [`Poles::nearest`] and each
    /// bra's coupling against the solve. The walk runs once a bra, once
    /// with none, each bra's T and t1 built in turn from its own inputs and
    /// its `y` contracted from the walk's slabs beside the state's own; the
    /// energy, poles and amplitudes are the first pass's. U is read into
    /// the head of `span` when one is given (the answer's `u` then empty),
    /// else onto the heap.
    #[track_caller]
    pub(super) fn class(
        &mut self,
        class: Class,
        blocks: &impl BlockSource,
        step: usize,
        entry: Entry<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<(ClassEnergy, f64, Vec<f64>)> {
        let Entry {
            floor,
            span,
            bras,
            mut amplitudes,
        } = entry;
        let gpu = self.gpu;
        let counts = self.counts;
        let n = counts.act;
        let (d, extent) = sizes(class, counts);
        let n1 = n1(class, n);
        let built = matrices(class);
        let made_len: usize = built.iter().map(|b| b.len(n)).sum();
        // A bra's T and t1 at a time.
        let slots = usize::from(!bras.is_empty());
        let (made, mut rest) = split_at_mut(scratch, made_len);
        let (t, mut rest) = split_at_mut(&mut rest, d * d);
        let (t1, mut rest) = split_at_mut(&mut rest, d * n1);
        let (bt, mut rest) = split_at_mut(&mut rest, slots * d * d);
        let (bt1, region) = split_at_mut(&mut rest, slots * d * n1);
        let mut spans = Spans {
            made,
            t,
            t1,
            bt,
            bt1,
            region,
        };

        let inputs = self.inputs;
        make_all(
            gpu,
            n,
            built,
            inputs,
            false,
            &mut spans.made,
            &mut spans.region,
        )?;
        let solve = scope!(info, "solve");
        let ket = self.ket(class, floor, None, span.is_none(), &mut spans, info)?;
        let m = match &ket {
            Ket::Own(solved) => solved.lambda.len(),
            Ket::Of(_, m) => *m,
        };
        // A state's own U, the caller's span's head or the heap's.
        let u = self.own_u(class, d * m, &ket, span, &spans.region)?;
        solve.end([gpu.stream()])?;

        // The ket's amplitudes held whole only where asked, reserved at
        // their exact length: grown push by push, the capacity doubles up
        // to twice it.
        #[expect(
            clippy::disallowed_methods,
            reason = "a ket's amplitudes, held whole only by a lone state's walk whose caller reads them; sized once, not doubled"
        )]
        let g = match (&ket, &amplitudes) {
            (Ket::Own(_), Amplitudes::Held) => {
                Vec::with_capacity(tuples(class, counts, extent) * m)
            }
            _ => Vec::new(),
        };
        let mut totals = Totals {
            energy: 0.0,
            poles: Poles::new(),
            g,
        };
        let mut couplings = Vec::new();
        // A bra reads no exchange rows.
        for pass in 0..bras.len().max(1) {
            let bra = bras.get(pass).copied();
            let of = Pass {
                class,
                ket: &ket,
                m,
                u,
                bra: bra.is_some(),
                first: pass == 0,
            };
            if let Some(bra) = bra {
                self.bra_sides(&of, bra, &mut spans)?;
            }
            let coupled = self.pass(&of, blocks, step, &mut totals, &mut amplitudes, &mut spans)?;
            if bra.is_some() {
                couplings.push(coupled);
            }
        }
        answer(class, d, ket, totals, couplings)
    }

    /// Returns a state's own U, `len` doubles: the head of `span`, read there, or the heap's.
    ///
    /// A transition entry's is empty.
    #[track_caller]
    fn own_u<'u>(
        &mut self,
        class: Class,
        len: usize,
        ket: &'u Ket<'_>,
        span: Option<&'u mut [f64]>,
        region: &impl DeviceSlice<f64>,
    ) -> Result<&'u [f64]> {
        let d = sizes(class, self.counts).0;
        Ok(match (ket, span) {
            (Ket::Own(_), Some(span)) => {
                let held = span.len();
                let Some(to) = span.get_mut(..len) else {
                    return Err(Error::config(format!(
                        "nevpt2 PC {class:?}: its span is {held} doubles, under the {len} of its U"
                    )));
                };
                self.read(&part(region, u_at(d), len), |u| to.copy_from_slice(u))?;
                to
            }
            (Ket::Own(solved), None) => &solved.u,
            (Ket::Of(..), _) => &[],
        })
    }

    /// Lays `bra`'s T and t1 against the state's own U in the bra's slots.
    #[track_caller]
    fn bra_sides(
        &mut self,
        of: &Pass<'_, '_>,
        bra: &EnergyInputs<'_>,
        spans: &mut Spans<'_>,
    ) -> Status {
        let (gpu, counts) = (self.gpu, self.counts);
        let (class, m, u) = (of.class, of.m, of.u);
        let n = counts.act;
        let d = sizes(class, counts).0;
        let Ket::Own(_) = of.ket else {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: a transition entry's walk takes no bra"
            )));
        };
        let of = transition_matrices(class);
        let of_len: usize = of.iter().map(|b| b.len(n)).sum();
        make_all(gpu, n, of, bra, true, &mut spans.made, &mut spans.region)?;
        let made = part(&spans.made, 0, of_len);
        let get = |which: Intermediate| intermediate(of, n, &made, which);
        let mut of_bra = Walk {
            gpu,
            counts,
            inputs: bra,
            host: &mut *self.host,
            host_info: &mut *self.host_info,
        };
        let sides = Sides {
            t: &mut spans.bt,
            t1: &mut spans.bt1,
        };
        of_bra.transition(class, &get, Modes { d, m }, u, sides, &mut spans.region)
    }
}
