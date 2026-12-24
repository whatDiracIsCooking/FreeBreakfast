//! `to += c × from` for two arrays walked by strides: the one loop behind
//! every permutation, diagonal, sum over an axis and repeat of the executor.

use contracts::debug_requires;

/// The side of the square tiles a transposition is made in.
const TILE: usize = 16;

/// One index of the loop, and how far a step of it goes in either array.
#[derive(Clone, Copy, Debug)]
pub struct Axis {
    pub length: usize,
    /// 0: repeated.
    pub from: usize,
    /// 0: summed.
    pub to: usize,
}

/// Adds `c` times the elements of `from` over all `axes`, both arrays
/// starting at their first element.
#[debug_requires(past(axes, |x| x.from) <= from.len(), "the axes stay within from")]
#[debug_requires(past(axes, |x| x.to) <= to.len(), "the axes stay within to")]
pub fn add(to: &mut [f64], from: &[f64], axes: &[Axis], c: f64) {
    if axes.iter().any(|x| x.length == 0) {
        return;
    }
    let mut axes = fused(axes);
    // Innermost the axis that is contiguous in `to`, next the one in `from`.
    let inner = take(&mut axes, |x| x.to == 1);
    let next = match inner {
        Some(x) if x.from == 1 => None,
        _ => take(&mut axes, |x| x.from == 1),
    };
    let unit = Axis {
        length: 1,
        from: 1,
        to: 1,
    };
    let (inner, next) = match (inner, next) {
        (Some(inner), next) => (inner, next.unwrap_or(unit)),
        // Nothing contiguous in `to`: a sum, or a diagonal of it.
        (None, Some(next)) => (next, unit),
        (None, None) => (axes.pop().unwrap_or(unit), unit),
    };
    walk(to, from, &axes, &mut |to, from| {
        tiled(to, from, inner, next, c);
    });
}

/// One past the last element the axes reach, 0 where one is empty.
fn past(axes: &[Axis], stride: impl Fn(&Axis) -> usize) -> usize {
    let last = axes
        .iter()
        .try_fold(0, |sum, x| Some(sum + x.length.checked_sub(1)? * stride(x)));
    last.map_or(0, |last| last + 1)
}

/// The axes longer than 1, by their stride in `to`, neighbours that are one
/// contiguous walk in both arrays made one.
fn fused(axes: &[Axis]) -> Vec<Axis> {
    let mut axes: Vec<Axis> = axes.iter().copied().filter(|x| x.length > 1).collect();
    axes.sort_by_key(|x| (x.to, x.from));
    let mut out: Vec<Axis> = Vec::with_capacity(axes.len());
    for x in axes {
        match out.last_mut() {
            Some(y) if x.to == y.to * y.length && x.from == y.from * y.length => {
                y.length *= x.length;
            }
            _ => out.push(x),
        }
    }
    out
}

fn take(axes: &mut Vec<Axis>, which: impl Fn(&Axis) -> bool) -> Option<Axis> {
    let place = axes.iter().position(which)?;
    Some(axes.remove(place))
}

/// `body` at every index of `axes`, the last outermost.
fn walk(to: &mut [f64], from: &[f64], axes: &[Axis], body: &mut impl FnMut(&mut [f64], &[f64])) {
    match axes.split_last() {
        None => body(to, from),
        Some((x, rest)) => {
            for k in 0..x.length {
                walk(&mut to[k * x.to..], &from[k * x.from..], rest, body);
            }
        }
    }
}

/// The two innermost loops, in tiles.
fn tiled(to: &mut [f64], from: &[f64], inner: Axis, next: Axis, c: f64) {
    if next.length == 1 {
        return line(to, from, inner, c);
    }
    for low in (0..next.length).step_by(TILE) {
        let high = next.length.min(low + TILE);
        for start in (0..inner.length).step_by(TILE) {
            let part = Axis {
                length: TILE.min(inner.length - start),
                ..inner
            };
            for k in low..high {
                line(
                    &mut to[k * next.to + start * inner.to..],
                    &from[k * next.from + start * inner.from..],
                    part,
                    c,
                );
            }
        }
    }
}

#[inline]
fn line(to: &mut [f64], from: &[f64], x: Axis, c: f64) {
    match (x.to, x.from) {
        (1, 1) => {
            let pairs = to[..x.length].iter_mut().zip(&from[..x.length]);
            pairs.for_each(|(to, from)| *to += c * from);
        }
        (1, 0) => {
            let value = c * from[0];
            to[..x.length].iter_mut().for_each(|to| *to += value);
        }
        (1, stride) => {
            let from = from.iter().step_by(stride);
            to[..x.length]
                .iter_mut()
                .zip(from)
                .for_each(|(to, from)| *to += c * from);
        }
        (to_stride, stride) => {
            for k in 0..x.length {
                to[k * to_stride] += c * from[k * stride];
            }
        }
    }
}
