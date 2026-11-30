//! A ring's rotation, the one both rings of the manager turn: B's build
//! (`builder.rs`, `ring`) and a J/K pass (`pass.rs`, `gpu_pass`).

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::lt;

/// Every turn of `turns` through a ring of `depth` buffers, turn `t` on
/// buffer `t % depth`: what that buffer's last turn left in flight is
/// handed to `land` first, then `enqueue` enqueues the turn on the buffer
/// and returns its flight, parked there until the buffer comes round.
/// After the last turn every buffer's flight is landed, in buffer order,
/// so nothing is in flight when it returns. `homes` is what both reach:
/// the buffers' host ends, which a landing brings home and a turn takes.
/// On an error it returns at once, the flights still parked dropped
/// unlanded.
#[debug_requires(lt!(0, depth), "a ring of at least one buffer")]
pub(super) fn rotate<T, F, H>(
    depth: usize,
    turns: impl IntoIterator<Item = T>,
    homes: &mut H,
    mut enqueue: impl FnMut(&mut H, usize, T) -> Result<F>,
    mut land: impl FnMut(&mut H, usize, F) -> Status,
) -> Status {
    let mut in_flight: Vec<Option<F>> = (0..depth).map(|_| None).collect();
    for (turn, t) in turns.into_iter().enumerate() {
        let s = turn % depth;
        if let Some(flight) = in_flight[s].take() {
            land(homes, s, flight)?;
        }
        in_flight[s] = Some(enqueue(homes, s, t)?);
    }
    for (s, flight) in in_flight.into_iter().enumerate() {
        if let Some(flight) = flight {
            land(homes, s, flight)?;
        }
    }
    Ok(())
}
