//! Lends the streamed walk its stage: the source and each seed's bars cut
//! from it, the walk run over them and the bars flushed.

use std::ops::DerefMut;

use fb_core::error_handling::Result;
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, HostSliceMut, PartMut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_mcscf::cut;

use super::b_read::BPieces;
use super::lambda::frame_streamed;
use super::layout::Built;
use super::reverse::{source, whole};
use crate::integrals::{Drains, LambdaRows, Streamed, StreamedBars, with_spare};

/// Lends a streamed walk its stage.
///
/// Four device slots end to end, the source's two then the bars' two, each
/// [`streamed_scratch`]'s doubles, and two pinned ends that hold a slot
/// each, the source's then the bars'. With two streams `beside`, the
/// source's then the bars', a copy runs beside the gemms: the source's two
/// slots are cut in three and k seeds' bars' 2k in 2k + 1, the same
/// doubles, so that one is spare, unless a slot holds its block whole or
/// the smaller one would not hold a row ([`Streamed`], [`Drains`]).
///
/// The slots and ends alone convert, every copy waited for where it is
/// made.
///
/// [`streamed_scratch`]: crate::integrals::streamed_scratch
pub struct WalkStage<'s, 'p, H> {
    /// The four slots.
    pub slots: &'s mut PartMut<'p, f64>,
    /// The source's pinned end and the bars'.
    pub ends: [&'s mut Option<H>; 2],
    /// The step's streams the source's and the bars' copies run on, the
    /// walk's own while it runs.
    pub beside: Option<[&'s ForkStream; 2]>,
}

impl<'s, 'p, H> From<(&'s mut PartMut<'p, f64>, [&'s mut Option<H>; 2])> for WalkStage<'s, 'p, H> {
    fn from((slots, ends): (&'s mut PartMut<'p, f64>, [&'s mut Option<H>; 2])) -> Self {
        WalkStage {
            slots,
            ends,
            beside: None,
        }
    }
}

/// A seed's part of the streamed walk's target: its B_aa, B_ca and B_va
/// bars, and its Λ.
pub(in crate::nevpt2) struct StreamedSeed<'s, 'p> {
    pub(in crate::nevpt2) resident: [&'s mut PartMut<'p, f64>; 3],
    pub(in crate::nevpt2) lambda: LambdaRows<'s>,
}

/// `run` over the streamed source of `built`'s blocks and B's pieces `b`,
/// and each of `seeds`' streamed bars, in the slots of `stage`; then every
/// seed's bars flushed. The source's runs are capped at a bar slot's.
pub(in crate::nevpt2) fn over_stage<H, T>(
    gpu: &GpuResources,
    built: &Built<'_>,
    stage: &mut WalkStage<'_, '_, H>,
    b: BPieces<'_, '_, H>,
    seeds: Vec<StreamedSeed<'_, '_>>,
    run: impl FnOnce(&Streamed<'_, H>, &mut [StreamedBars<'_, H>]) -> Result<T>,
) -> Result<T>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let s = built.shape;
    let k = seeds.len();
    let WalkStage {
        slots,
        ends: [end, bars_end],
        beside,
    } = stage;
    let [up, down] = beside.map_or([None, None], |[up, down]| [Some(up), Some(down)]);
    let half = slots.len() / 2;
    let (mut from, onto) = split_at_mut(*slots, half);
    let spare = down.and_then(|down| with_spare(&s.counts(), half, k).map(|each| (each, down)));
    let each = spare.map_or(half / 2 / k, |(each, _)| each);
    let source = source(&s, built, b, &mut from, end, up).runs_within(each);
    let lens: Vec<usize> =
        std::iter::repeat_n(each, 2 * k + usize::from(spare.is_some())).collect();
    cut(
        onto,
        &lens,
        Vec::new(),
        |subs: &mut [PartMut<'_, f64>]| {
            let (bars, last) = subs.split_at_mut(2 * k);
            let (mut residents, mut lambdas) = (Vec::new(), Vec::new());
            for seed in seeds {
                residents.push(seed.resident);
                lambdas.push(seed.lambda);
            }
            let mut drains = Drains::new(lambdas, s.f, &mut **bars_end);
            if let (Some((_, down)), Some(last)) = (spare, last.first_mut()) {
                drains = drains.beside(whole(last), down);
            }
            let mut targets = Vec::new();
            for (seed, (resident, two)) in residents
                .into_iter()
                .zip(bars.as_chunks_mut::<2>().0)
                .enumerate()
            {
                let [cv, vc] = two;
                targets.push(frame_streamed(
                    &s,
                    resident,
                    [whole(cv), whole(vc)],
                    &drains,
                    seed,
                ));
            }
            let got = run(&source, &mut targets)?;
            let _flush = scope!("bars flush");
            for target in &mut targets {
                target.flush(gpu)?;
            }
            Ok(got)
        },
    )
}
