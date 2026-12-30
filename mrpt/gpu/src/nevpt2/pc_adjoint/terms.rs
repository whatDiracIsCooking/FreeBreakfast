//! Forms the host's side of a batch: each tuple's Δ, the multipliers' seed-free terms and a run's upload.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSliceMut, HostSlice, Stream};
use fb_core_gpu::turn_read;

use crate::class::Class;
use crate::integrals::Counts;

/// The run of `src` from `from`, `dst.len()` doubles, up into `dst` as
/// one row, and `src` back after it. Its errors are the copy's, and
/// `InvalidConfig` for a run past a 32-bit count.
#[track_caller]
pub(super) fn up<H: HostSlice<f64>>(
    on: &Stream,
    dst: &mut impl DeviceSliceMut<f64>,
    src: H,
    from: usize,
) -> Result<H> {
    let len = dst.len();
    if len == 0 {
        return Ok(src);
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n = i32::try_from(len).map_err(|_| {
        Error::config(format!(
            "nevpt2 PC reverse: a run of {len} doubles up passes a 32-bit count"
        ))
    })?;
    turn_read!(on.upload_2d(dst, n, (src, from), n, (n, 1))?)
}

/// One read's multipliers' seed-free terms on the host (the module's
/// "The solve backwards" and "PC-QD"), each row-major as the read's `y`:
/// a seed's `a` is `W̄_JJ g + Σ_I W̄_IJ g_I` and its `ȳ`'s own rows
/// `W̄_JJ p + Σ_I W̄_IJ q_I` (Srsi's exchange rows its `a`), its bras' `ȳ`
/// `−W̄_IJ w`, so a seed's multipliers are a sum on the device; the bras'
/// couplings, the same at every seed; and `∂L/∂Δ`'s terms, the ket's
/// then each bra's, summed onto the orbital energies' bars. Each lies in
/// the walk's host end, written once a row but Sijr's `q`, which a
/// partner's row adds onto and so is zeroed.
pub(super) struct Terms<'b> {
    /// The ket's own amplitudes `g = y / (λ + Δ)`.
    pub(super) g: &'b mut [f64],
    /// Each bra's `g_I`.
    pub(super) gb: &'b mut [f64],
    /// The ket's `ȳ` on its own rows at a unit weight.
    pub(super) p: &'b mut [f64],
    /// Each bra's term of it.
    pub(super) q: &'b mut [f64],
    pub(super) w: &'b mut [f64],
    /// Each bra's `y`, the read's rows each.
    pub(super) ys: &'b [f64],
    pub(super) couplings: &'b mut [f64],
    /// The core orbitals' bars, a term's at its index times their count.
    pub(super) core_bar: &'b mut [f64],
    /// The virtual orbitals', laid as the core's.
    pub(super) virt_bar: &'b mut [f64],
}

/// What a tuple's energy pairs its row with: nothing, at its scale `c`;
/// its partner's row of the same read (Sijr's); or its exchange row
/// (Srsi's).
#[derive(Clone, Copy)]
pub(super) enum Pair {
    Single(f64),
    Row(usize),
    Exchange,
}

/// The batch a [`Terms::walk`] reads.
///
/// `class`'s tuples of the batch `[b0, b1)` over `counts`, and the
/// orbital energies `ec` and `ev`.
#[derive(Clone, Copy)]
pub(super) struct BatchOf<'a> {
    pub(super) counts: &'a Counts,
    pub(super) ec: &'a [f64],
    pub(super) ev: &'a [f64],
    pub(super) class: Class,
    pub(super) b0: usize,
    pub(super) b1: usize,
}

impl Terms<'_> {
    /// The read `y` of the batch `of` over the modes `λ`, its tuples in
    /// [`crate::nevpt2::pc`]'s order.
    pub(super) fn walk(&mut self, of: &BatchOf<'_>, y: &[f64], lambda: &[f64]) {
        let BatchOf {
            counts,
            ec,
            ev,
            class,
            b0,
            b1,
        } = *of;
        let (nc, nv, m) = (counts.core, counts.virt, lambda.len());
        let rows = self.g.len();
        // A tuple's modes a loop each: the ket's own terms, then each
        // bra's, each sum over its modes in their order.
        let mut each = |t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]| {
            let o = t * m;
            let yo = &y[o..o + m];
            let w_out = &mut self.w[o..o + m];
            let (g_out, p_out) = (&mut self.g[o..o + m], &mut self.p[o..o + m]);
            let mut own = 0.0;
            for (k, &l) in lambda.iter().enumerate() {
                let den = l + delta;
                let g = yo[k] / den;
                // The ket's own energy's w and ȳ, at a unit weight.
                let (w, p) = match pair {
                    Pair::Single(c) => (c * g, -2.0 * c * g),
                    Pair::Row(partner) => {
                        let gp = y[partner * m + k] / den;
                        (2.0 * g - gp, -(4.0 * g - 2.0 * gp))
                    }
                    Pair::Exchange => {
                        let gx = y[rows + o + k] / den;
                        (2.0 * g - gx, -(4.0 * g - gx))
                    }
                };
                (g_out[k], w_out[k], p_out[k]) = (g, w, p);
                own += g * w;
            }
            for &v in virt {
                self.virt_bar[v] += own;
            }
            for &i in core {
                self.core_bar[i] -= own;
            }
            // Each bra's coupling −Σ y_I w, bilinear in the two rows.
            for r in 0..self.couplings.len() {
                let at = r * rows + o;
                let yb = &self.ys[at..at + m];
                let mut coupling = self.couplings[r];
                let mut bra = 0.0;
                for (k, &l) in lambda.iter().enumerate() {
                    let gb = yb[k] / (l + delta);
                    self.gb[at + k] = gb;
                    match pair {
                        Pair::Single(c) => self.q[at + k] = -c * gb,
                        Pair::Row(partner) => {
                            self.q[at + k] -= 2.0 * gb;
                            self.q[r * rows + partner * m + k] += gb;
                        }
                        Pair::Exchange => self.q[at + k] = -2.0 * gb,
                    }
                    coupling -= yb[k] * w_out[k];
                    bra += gb * w_out[k];
                }
                self.couplings[r] = coupling;
                for &v in virt {
                    self.virt_bar[(1 + r) * nv + v] += bra;
                }
                for &i in core {
                    self.core_bar[(1 + r) * nc + i] -= bra;
                }
            }
        };
        each_tuple(counts, (ec, ev), class, (b0, b1), &mut each);
    }
}

/// Each tuple of `class`'s batch `[b0, b1)` over the orbital energies
/// `(e_core, e_virt)`, in [`crate::nevpt2::pc`]'s order, handed to `each` as its
/// index within the batch, what its energy pairs its row with, its Δ, and
/// the virtual and the core orbitals whose energies Δ adds and takes.
pub(super) fn each_tuple(
    counts: &Counts,
    (ec, ev): (&[f64], &[f64]),
    class: Class,
    (b0, b1): (usize, usize),
    each: &mut impl FnMut(usize, Pair, f64, &[usize], &[usize]),
) {
    let (nc, nv) = (counts.core, counts.virt);
    let nb = b1 - b0;
    match class {
        Class::Sr => {
            for r in 0..nb {
                each(r, Pair::Single(1.0), ev[b0 + r], &[b0 + r], &[]);
            }
        }
        Class::Si => {
            for i in 0..nb {
                each(i, Pair::Single(1.0), -ec[b0 + i], &[], &[b0 + i]);
            }
        }
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for r in 0..nb {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let delta = ev[b0 + r] - e_j - e_i;
                        each(
                            at(r, j, i),
                            Pair::Row(at(r, i, j)),
                            delta,
                            &[b0 + r],
                            &[j, i],
                        );
                    }
                }
            }
        }
        Class::Srsi => {
            for r in 0..nb {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        let delta = ev[b0 + r] + e_s - e_i;
                        each(t, Pair::Exchange, delta, &[b0 + r, s], &[i]);
                    }
                }
            }
        }
        Class::Srs => {
            for r in 0..nb {
                for (s, &e_s) in ev.iter().enumerate() {
                    let delta = ev[b0 + r] + e_s;
                    each(r * nv + s, Pair::Single(0.5), delta, &[b0 + r, s], &[]);
                }
            }
        }
        Class::Sij => {
            for i in 0..nb {
                for (j, &e_j) in ec.iter().enumerate() {
                    let delta = -(ec[b0 + i] + e_j);
                    each(i * nc + j, Pair::Single(0.5), delta, &[], &[b0 + i, j]);
                }
            }
        }
        Class::Sir => {
            for r in 0..nb {
                for (i, &e_i) in ec.iter().enumerate() {
                    let delta = ev[b0 + r] - e_i;
                    each(r * nc + i, Pair::Single(1.0), delta, &[b0 + r], &[i]);
                }
            }
        }
        Class::Sijrs => {}
    }
}

/// Δ of each tuple of the batch `[b0, b1)` over the orbital energies
/// `(e_core, e_virt)` into `into`, in [`crate::nevpt2::pc`]'s order.
pub(super) fn deltas(
    (ec, ev): (&[f64], &[f64]),
    class: Class,
    (b0, b1): (usize, usize),
    into: &mut [f64],
) {
    fn fill(into: &mut [f64], values: impl Iterator<Item = f64>) {
        for (to, v) in into.iter_mut().zip(values) {
            *to = v;
        }
    }
    let (rv, rc) = (
        &ev[b0.min(ev.len())..b1.min(ev.len())],
        &ec[b0.min(ec.len())..b1.min(ec.len())],
    );
    match class {
        Class::Sr => fill(into, rv.iter().copied()),
        Class::Si => fill(into, rc.iter().map(|e| -e)),
        Class::Sijr => fill(
            into,
            rv.iter().flat_map(|&e_r| {
                ec.iter()
                    .flat_map(move |&e_j| ec.iter().map(move |&e_i| e_r - e_j - e_i))
            }),
        ),
        Class::Srsi => fill(
            into,
            rv.iter().flat_map(|&e_r| {
                ev.iter()
                    .flat_map(move |&e_s| ec.iter().map(move |&e_i| e_r + e_s - e_i))
            }),
        ),
        Class::Srs => fill(
            into,
            rv.iter()
                .flat_map(|&e_r| ev.iter().map(move |&e_s| e_r + e_s)),
        ),
        Class::Sij => fill(
            into,
            rc.iter()
                .flat_map(|&e_i| ec.iter().map(move |&e_j| -(e_i + e_j))),
        ),
        Class::Sir => fill(
            into,
            rv.iter()
                .flat_map(|&e_r| ec.iter().map(move |&e_i| e_r - e_i)),
        ),
        Class::Sijrs => {}
    }
}

#[cfg(test)]
mod tests;
