//! Solves the uniform walk's stacked pencil, or lays a fixed walk's held U, and forms every root's T and t1 against it.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, HostSliceMut, PartMut, part, part_mut};

use super::super::held::{Held, HeldField};
use super::{Stack, Stacked};
use crate::class_solve::{Solved, Walk};
use crate::nevpt2::pc::right_sides;

/// The forward's pencil over every root's span, its U onto the stack's
/// tenant; of a fixed walk the held set's U and λ, nothing solved.
///
/// # Errors
/// A copy's failure, and the pencil's, with the states it stacks.
#[track_caller]
pub(super) fn pencil_or_held<B, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: Stacked,
    held: Option<&Held<B>>,
    floor: f64,
    st: &mut Stack<'_>,
    region: &mut PartMut<'_, f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Solved>
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Stacked {
        class, roots, big, ..
    } = of;
    let gpu = walk.gpu;
    let on = gpu.stream();
    let solved = if let Some(held) = held {
        let m = held.lambda.len();
        held.u
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut st.u, 0, big * m))?;
        Solved {
            lambda: held.lambda.clone(),
            dropped: big - m,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
        }
    } else {
        let solved = walk
            .pencil(
                class,
                (&st.s_all, &st.a_all, (0, big)),
                big,
                floor,
                region,
                info,
            )
            .map_err(|e| e.with_context(format!("states 0..{roots}")))?;
        let m = solved.lambda.len();
        on.copy_device(
            &mut part_mut(&mut st.u, 0, big * m),
            &part(&*region, 0, big * m),
        )?;
        solved
    };
    Ok(solved)
}

/// Every root's T and t1 against U's `m` kept modes, their bars and M
/// and M_Δ zeroed, then a fixed walk's held M and M_Δ onto theirs.
///
/// # Errors
/// A gemm's, a zero's or a copy's failure.
#[track_caller]
pub(super) fn t_and_zeros<B, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: Stacked,
    held: Option<&Held<B>>,
    m: usize,
    st: &mut Stack<'_>,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Stacked {
        class,
        roots,
        d,
        big,
    } = of;
    let gpu = walk.gpu;
    let on = gpu.stream();
    let u = part(&st.u, 0, big * m);
    right_sides(
        gpu,
        class,
        (d, roots),
        (u, 0, m),
        (&st.b_all, &st.s1_all),
        (&mut st.ts, &mut st.t1s),
    )?;
    for x in [
        &mut st.t_bars,
        &mut st.t1_bars,
        &mut st.mgg,
        &mut st.mgg_delta,
    ] {
        on.zero(x)?;
    }
    if let Some(held) = held {
        held.m
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut st.mgg, 0, m * m))?;
        let mut to = part_mut(&mut st.mgg_delta, 0, m * m);
        held.m_delta.onto(gpu, &mut *walk.host, &mut to)?;
    }
    Ok(())
}
